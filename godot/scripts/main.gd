extends Node
## Metro Sequence -- Godot realtime port driver (2026-12-19).
##
## Pipeline: SC/export_godot.py (Blender, CPU) converts metro_sequence.blend
## into assets/metro_sequence.glb + assets/anim.json + assets/scene.json.
## This script rebuilds the scene from those, replays every animated value
## deterministically (camera, objects, lights, visibility, material glow),
## and captures PNG frames at 60 fps (resumable).
##
## Command line (args after "--"):
##   (none)                    preview at PREVIEW_FRAME, window stays open
##   validate                  build + replay one frame + report (headless-safe)
##   test [frame] [dir]        single frame -> <dir>/test_f####.png
##   capture [f0] [f1] [dir]   frames f0..f1 -> <dir>/frame_####.png (resumable)
##
## Coordinates: the glb is Y-up (glTF); anim/scene data are Blender Z-up.
## C3 maps (x,y,z)->(x,z,-y) -- the same conversion the glTF exporter applies
## to geometry -- so camera/lights align with the imported meshes. Animated
## objects are CHILDREN of the imported hierarchy, so their local transforms
## are conjugated: G = C3 * B * C3^-1 (scale axes permute to match).

const PREVIEW_FRAME := 777
# Output folder for captured frames. Override with the METRO_FRAMES
# environment variable; otherwise it lands in the OS user dir.
const DEFAULT_OUTDIR_FALLBACK := "user://godot_frames"

static func _default_outdir() -> String:
	var e := OS.get_environment("METRO_FRAMES")
	return e if e != "" else DEFAULT_OUTDIR_FALLBACK

# --- tuning knobs (the "recheck lights/fog/textures" loop lives here) -----
const LIGHT_GAIN := 0.02        # Blender watts -> Godot light energy
const FOG_GAIN := 5.0           # x Blender scatter density -> volumetric fog density
const FOG_AERIAL := 0.015       # distance-haze (aerial-perspective) density; 0 disables
const GLOW_LEVEL := 0.7         # bloom on bright emissives; 0 disables
const EMIT_GAIN := 1.0          # Blender emission strength -> Godot multiplier
const CAM_FOV_GAIN := 1.0       # >1 widens framing if test frames look tight
const SHADOW_MIN_ENERGY := 5.0  # lights below this (post-gain) cast no shadow
const OMNI_RANGE := 18.0        # point-light reach (m)
const SPOT_RANGE := 60.0        # spot reach (m); headlights need the tunnel
const SPOT_HALF_ANGLE := true   # Godot spot_angle: half vs full cone convention
const FOG_EMISSION := 0.12      # fog self-emission; single-scatter fog needs a
                                # little to soften harsh shadows (fog docs)
const AREA_GAIN := 1.0          # extra multiplier on AreaLight3D energy (tune interior)
const AREA_RANGE := 25.0        # AreaLight3D reach (m); Godot default 5.0 is too short
const AREA_ATTEN := 2.0         # 2.0 = physical inverse-square (Cycles match); 1.0 = even
const GLASS_ALPHA := 0.2         # alpha for transmission-glass materials (see _apply_material_overrides)
const MSAA := Viewport.MSAA_2X

var anim := {}
var sd := {}
var cam: Camera3D
var root_scene: Node3D

var c3 := Basis(Vector3(1, 0, 0), -PI / 2.0)   # Blender -> Godot axes
var c3i := Basis()

var node_map := {}       # imported node name -> Node3D
var norm_map := {}       # normalised name -> Node3D (fallback matching)
var res_map := {}        # blender animated-object name -> Node3D
var vis_map := {}        # blender visibility-object name -> Node3D
var light_map := {}      # blender light name -> Light3D
var mat_map := {}        # material name -> Array[Material]
var mat_targets := {}    # anim key -> {mats, meta, prop}
var unmatched_mat_anim := 0

var ptr := {}            # sparse-channel key -> row index
var last_frame := -1

var _prop_cache := {}


# ================================================================ lifecycle
func _ready() -> void:
	var args := OS.get_cmdline_user_args()
	var mode := "preview"
	if args.size() > 0:
		mode = String(args[0])
	if not _load_data():
		push_error("data load failed -- is SC/godot/assets populated?")
		get_tree().quit(1)
		return
	_build()
	get_viewport().msaa_3d = MSAA
	match mode:
		"validate":
			_validate()
			get_tree().quit(0)
		"test":
			var f := PREVIEW_FRAME
			if args.size() > 1:
				f = int(args[1])
			var od := _default_outdir()
			if args.size() > 2:
				od = String(args[2])
			await _test_frame(f, od)
			get_tree().quit(0)
		"capture":
			var f0 := 1
			if args.size() > 1:
				f0 = int(args[1])
			var f1 := int(sd.get("frames_out", 3825))
			if args.size() > 2:
				f1 = int(args[2])
			var od2 := _default_outdir()
			if args.size() > 3:
				od2 = String(args[3])
			await _capture(f0, f1, od2)
			print("CAPTURE DONE %d..%d -> %s" % [f0, f1, od2])
			get_tree().quit(0)
		_:
			_apply_frame(PREVIEW_FRAME)
			print("PREVIEW: frame %d (window open; close to quit)" % PREVIEW_FRAME)


func _load_data() -> bool:
	var paths := {"anim": "res://assets/anim.json",
				  "scene": "res://assets/scene.json"}
	for key in paths:
		var t := FileAccess.get_file_as_string(paths[key])
		if t.is_empty():
			push_error("cannot read " + paths[key])
			return false
		var v: Variant = JSON.parse_string(t)
		if v == null:
			push_error("JSON parse failed: " + paths[key])
			return false
		if key == "anim":
			anim = v
		else:
			sd = v
	return true


# ================================================================ build
func _build() -> void:
	c3i = c3.inverse()
	var ps: PackedScene = load("res://assets/metro_sequence.glb")
	if ps == null:
		push_error("glb failed to load -- run: godot --headless --import")
		return
	root_scene = ps.instantiate()
	add_child(root_scene)

	# node maps
	var all_nodes := root_scene.find_children("*", "Node3D", true, false)
	for n in all_nodes:
		if not node_map.has(n.name):
			node_map[n.name] = n
		var k := _norm(n.name)
		if not norm_map.has(k):
			norm_map[k] = n

	# lights (top-level; world positions come per-frame from anim.json) --
	# built BEFORE visibility resolution so light-parented objects (the wraith
	# eye light) can be matched too
	for rec in sd.get("lights", []):
		_build_light(rec)

	# resolve animated + visibility objects once (per-frame lookups stay exact)
	var missing := []
	for n in sd.get("animated_objects", []):
		var found := _find_node(String(n))
		if found != null:
			res_map[n] = found
		else:
			missing.append(n)
	for n in sd.get("visibility_objects", []):
		var found := _find_node(String(n))
		if found == null and light_map.has(String(n)):
			found = light_map[n]   # e.g. SilhouetteTrain_eyeL is a LIGHT
		if found != null:
			vis_map[n] = found
		else:
			missing.append(n)
	if not missing.is_empty():
		push_warning("unmatched nodes (%d): %s" % [missing.size(), missing.slice(0, 10)])

	# materials
	var mis := root_scene.find_children("*", "MeshInstance3D", true, false)
	for mi in mis:
		var mi3: MeshInstance3D = mi as MeshInstance3D
		if mi3 == null:
			continue
		# Godot 4.7: MeshInstance3D has no get_surface_count(); the surface list
		# lives on the Mesh resource, per-instance overrides in
		# surface_material_override.
		var mesh := mi3.mesh
		if mesh == null:
			continue
		var overrides := {}
		if _has_prop(mi3, "surface_material_override"):
			overrides = mi3.surface_material_override
		for si in mesh.get_surface_count():
			var m: Material = overrides.get(si)
			if m == null:
				m = mesh.surface_get_material(si)
			if m == null:
				continue
			var mn := String(m.resource_name)
			if not mat_map.has(mn):
				mat_map[mn] = []
			if not mat_map[mn].has(m):
				mat_map[mn].append(m)
	_apply_material_overrides()
	_set_shadow_casting(mis)
	_build_mat_anim_targets()

	# camera
	cam = Camera3D.new()
	var cp: Dictionary = sd.get("camera", {})
	cam.fov = float(cp.get("vfov_deg", 45.7)) * CAM_FOV_GAIN
	cam.near = float(cp.get("clip_start", 0.1))
	cam.far = float(cp.get("clip_end", 1000.0))
	cam.current = true
	add_child(cam)

	# world environment: AGX tonemap + volumetric & aerial fog + glow
	var we := WorldEnvironment.new()
	var env := Environment.new()
	we.environment = env
	add_child(we)
	# AgX tonemapping - matches Blender's AgX view transform (filmic highlight
	# rolloff, no CG-flat clipping). TONE_MAPPER_AGX = 4 in Godot 4.7.
	_set_first(env, ["tonemap_mode"], 4)
	var fog: Dictionary = sd.get("fog", {})
	var fc: Array = fog.get("color", [0.5, 0.5, 0.5])
	env.set("volumetric_fog_enabled", true)
	_set_first(env, ["volumetric_fog_density", "fog_density"],
			 float(fog.get("density", 0.01)) * FOG_GAIN)
	_set_first(env, ["volumetric_fog_albedo", "fog_albedo"],
			 Color(fc[0], fc[1], fc[2]))
	_set_first(env, ["volumetric_fog_anisotropy"], 0.4)   # forward scatter (Cycles match)
	# Fog self-emission: single-scattering fog renders harsh and goes black in unlit
	# areas; a little emission tinted to the fog albedo softens the shadows and gives
	# the haze an ambient body (volumetric-fog docs). Subtle -- too much flattens dark.
	_set_first(env, ["volumetric_fog_emission"], Color(fc[0], fc[1], fc[2]) * FOG_EMISSION)
	# Temporal reprojection OFF for capture: it blends the previous frame's fog, ghosting
	# the moving/flickering lights (light-death cascade, streaming tunnel lights) and the
	# moving camera (docs warn re moving lights). use_filter already smooths the fog, so
	# the per-frame capture stays clean and deterministic.
	_set_first(env, ["volumetric_fog_temporal_reprojection_enabled"], false)
	# Aerial-perspective fog: light-independent distance haze - the fog that is
	# actually visible in a dark scene (volumetric fog needs light to scatter in).
	if FOG_AERIAL > 0.0:
		_set_first(env, ["fog_enabled"], true)
		_set_first(env, ["fog_mode"], 0)   # FOG_MODE_EXPONENTIAL
		_set_first(env, ["fog_density"], FOG_AERIAL)
		_set_first(env, ["fog_light_color"], Color(fc[0] * 0.55, fc[1] * 0.55, fc[2] * 0.55))
	# Glow/bloom on bright emissives (ceiling strips, signs, wraith eyes).
	if GLOW_LEVEL > 0.0:
		_set_first(env, ["glow_enabled"], true)
		_set_first(env, ["glow_intensity"], GLOW_LEVEL)
		_set_first(env, ["glow_bloom"], 0.05)
		_set_first(env, ["glow_blend_mode"], 0)   # GLOW_BLEND_MODE_ADDITIVE
		_set_first(env, ["glow_hdr_threshold"], 1.0)
	var bg: Dictionary = fog.get("background", {})
	if bg.has("color"):
		var bc: Array = bg["color"]
		env.background_color = Color(bc[0], bc[1], bc[2]) * float(bg.get("strength", 1.0))
	_set_first(env, ["ambient_light_source"], 0)   # 0 = BG (from background color)
	print("BUILD: nodes=%d lights=%d materials_matched=%d/%d vis=%d mat_anim=%d/%d"
		% [node_map.size(), light_map.size(), mat_map.size(),
		   sd.get("materials", {}).size(), vis_map.size(),
		   mat_targets.size(), sd.get("mat_anim", {}).size()])


func _build_light(rec: Dictionary) -> void:
	var bt := String(rec["blender_type"])
	var q: Array = rec["rot_quat"]
	var basis_b := Basis(Quaternion(q[0], q[1], q[2], q[3]))
	var L: Light3D
	if bt == "POINT":
		var ol := OmniLight3D.new()
		_set_first(ol, ["omni_range", "range"], OMNI_RANGE)
		L = ol
	elif bt == "AREA":
		# Godot 4.7 HAS AreaLight3D (introduced in 4.7) -- the correct node for rectangular
		# emitters (ceiling strips, exit signs, neon). Emits along the node's local -Z, the
		# same convention as SpotLight3D, so the basis mapping below is unchanged. area_size
		# matches the Blender fixture; normalize_energy keeps total output size-independent.
		var al := AreaLight3D.new()
		var sx := float(rec.get("area_size", 1.0))
		var sy := float(rec.get("area_size_y", sx))
		_set_first(al, ["area_size"], Vector2(sx, sy))
		_set_first(al, ["area_normalize_energy"], true)
		_set_first(al, ["area_range"], AREA_RANGE)
		_set_first(al, ["area_attenuation"], AREA_ATTEN)
		L = al
	else:  # SPOT
		var sl := SpotLight3D.new()
		var full := rad_to_deg(float(rec.get("spot_size", 0.5)))
		_set_first(sl, ["spot_angle"], full / 2.0 if SPOT_HALF_ANGLE else full)
		_set_first(sl, ["spot_range", "range"], SPOT_RANGE)
		L = sl
	# add_child FIRST: global transforms only apply to nodes inside the tree
	add_child(L)
	light_map[rec["name"]] = L
	var gain := LIGHT_GAIN * (AREA_GAIN if bt == "AREA" else 1.0)
	L.light_energy = float(rec["energy"]) * gain
	var c: Array = rec["color"]
	L.light_color = Color(c[0], c[1], c[2])
	# area lights cast no shadow by default: PCSS area shadows are costly and look wrong
	# on low-subdivision meshes (docs) -- keep them selective/opt-in. Point/spot still
	# shadow above the energy threshold.
	#
	# force_shadow (set by fix_tunnels.py on the tunnel lights) OVERRIDES that
	# threshold. A dim light still has to OCCLUDE: without a shadow the tunnel
	# point lights passed straight through the train body and lit the carriage
	# interior, so the wash came from everywhere instead of only through the
	# windows. The threshold is a performance heuristic, not a lighting rule, and
	# silently disabling shadows here is what caused that leak.
	var want_shadow: bool = bool(rec.get("force_shadow", false))
	if not want_shadow:
		want_shadow = bt != "AREA" and float(rec["energy"]) * LIGHT_GAIN >= SHADOW_MIN_ENERGY
	L.shadow_enabled = want_shadow
	var p: Array = rec["pos"]
	L.global_position = c3 * Vector3(p[0], p[1], p[2])
	L.global_basis = c3 * basis_b


# Force the shadow-CASTING mode on every solid in the scene.
#
# Nothing in this project ever set cast_shadow, so every mesh fell back to the
# glTF importer default. The user's report -- "frame 2300 shows tunnel lights
# shining brightly through side walls", and "it could be the solid's property
# which is letting light through" -- is exactly what a shell that does not cast
# looks like. The light side was already proven correct: all 20 TunLight_* carry
# force_shadow in scene.json (blender_type POINT) and main.gd resolves them to
# shadow ON=20 / OFF=0. A light with shadows enabled and nothing to occlude it
# simply passes through the body, which is what the frames show.
#
# It matters most here because the tunnel point lights sit at x=-4.05 z=2.7 --
# about 1 m off the far skin AND above the 2.3 m roof -- so they rake the body
# at close range and spill over the top. Any mesh that does not cast lets that
# straight into the carriage instead of only through the glazing.
#
# Glazing is the deliberate exception: the user wants "rays only in via
# windows", so panes must not write a full opaque shadow or the windows go dark
# and the lit interior stops reading from the platform.
func _set_shadow_casting(mis: Array) -> void:
	var solids := 0
	var glazed := 0
	var glass_names := {}
	for mi in mis:
		var mi3 := mi as MeshInstance3D
		if mi3 == null or mi3.mesh == null:
			continue
		var is_glass := false
		for si in mi3.mesh.get_surface_count():
			var m: Material = mi3.mesh.surface_get_material(si)
			if m == null:
				continue
			# MATCH ON "glass" ONLY. The first attempt also matched "pane" and
			# "win", which caught "AdPanel0..5" (AdPANEL contains "pane") and so
			# switched the opaque advertising posters to non-casting -- exactly
			# the wrong way round, since a poster on the wall must occlude.
			# GDScript comments are '#'. Writing '//' here is a PARSE ERROR that
			# stops the whole script loading -- Godot then exits without rendering
			# a single frame, which silently invalidates any before/after image
			# comparison built on it.
			var mn := String(m.resource_name).to_lower()
			if "glass" in mn:
				is_glass = true
				glass_names[String(m.resource_name)] = true
		if _has_prop(mi3, "cast_shadow"):
			if is_glass:
				mi3.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				glazed += 1
			else:
				mi3.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON
				solids += 1
		# NOTE: no receive_shadows here. Godot 4 removed GeometryInstance3D.
		# receive_shadows (it was a Godot 3 property); surfaces receive shadows
		# unconditionally now. Assigning it raised
		#   SCRIPT ERROR: Invalid assignment of property or key 'receive_shadows'
		# which ABORTED _build before _build_mat_anim_targets() ran, silently
		# killing every light/material animation in the scene.
	var gn := ", ".join(glass_names.keys())
	print("SHADOWS: solids casting=%d  glazing not casting=%d  [%s]"
		% [solids, glazed, gn if not gn.is_empty() else "no glazing matched"])


func _apply_material_overrides() -> void:
	var mats_info: Dictionary = sd.get("materials", {})
	var emis_prop_logged := false
	var albedo_prop_logged := false
	for mn in mat_map.keys():
		if not mats_info.has(mn):
			continue
		var info: Dictionary = mats_info[mn]
		var emis_nodes: Array = info.get("emission_nodes", [])
		for m in mat_map[mn]:
			var sm: StandardMaterial3D = m as StandardMaterial3D
			if sm == null:
				continue
			if not bool(info.get("has_image", false)):
				if info.get("albedo") != null:
					var a: Array = info["albedo"]
					var col := Color(a[0], a[1], a[2], float(info.get("alpha", 1.0)))
					if _set_first(sm, ["albedo_color", "base_color"], col):
						if not albedo_prop_logged:
							print("MAT: albedo property = ", _first_present(sm, ["albedo_color", "base_color"]))
							albedo_prop_logged = true
					if float(info.get("alpha", 1.0)) < 1.0:
						_set_first(sm, ["transparency"], 1.0)
				_set_first(sm, ["metallic"], float(info.get("metallic", 0.0)))
				_set_first(sm, ["roughness"], float(info.get("roughness", 0.5)))
			# glass: Blender's Transmission Weight does not survive glTF (the exporter
			# records it in scene.json instead); recreate see-through with alpha blend
			# + near-mirror roughness so windows actually read as glass at night.
			if float(info.get("transmission", 0.0)) > 0.0:
				_set_first(sm, ["transparency"], 1.0)   # alpha blend
				var ga: Array = info.get("albedo", [0.75, 0.82, 0.8])
				_set_first(sm, ["albedo_color", "base_color"],
							Color(ga[0], ga[1], ga[2], GLASS_ALPHA))
				_set_first(sm, ["roughness"], 0.08)
				_set_first(sm, ["metallic"], 0.0)
			if emis_nodes.size() > 0:
				var en: Dictionary = emis_nodes[0]
				var ec: Array = en["color"]
				sm.emission = Color(ec[0], ec[1], ec[2])
				if _set_first(sm, ["emission_energy_multiplier", "emission_energy", "emission_strength"],
							 float(en["strength"]) * EMIT_GAIN):
					if not emis_prop_logged:
						print("MAT: emission property = ", _first_present(sm, ["emission_energy_multiplier", "emission_energy", "emission_strength"]))
						emis_prop_logged = true


func _build_mat_anim_targets() -> void:
	for k in sd.get("mat_anim", {}):
		var meta: Dictionary = sd["mat_anim"][k]
		var mn := String(meta["mat"])
		if not mat_map.has(mn):
			unmatched_mat_anim += 1
			continue
		var inp := String(meta["input"])
		var prop := ""
		if inp == "Strength" and String(meta.get("node_type", "")) == "EMISSION":
			prop = "emission_energy"
		elif inp == "Emission Color" and bool(meta.get("principled", false)):
			prop = "emission"
		elif inp == "Base Color" and bool(meta.get("principled", false)):
			prop = "albedo_color"
		if prop == "":
			unmatched_mat_anim += 1
			continue
		mat_targets[k] = {"mats": mat_map[mn], "meta": meta, "prop": prop}


# ================================================================ state replay
func _apply_frame(f: int) -> void:
	if cam == null:
		return
	if f < last_frame:
		ptr.clear()   # backward jump: replay every sparse channel from row 0
	last_frame = f
	var idx := f - 1
	var crow: Array = anim["camera"][idx]
	cam.global_position = c3 * Vector3(crow[0], crow[1], crow[2])
	cam.global_basis = c3 * Basis(Quaternion(crow[3], crow[4], crow[5], crow[6]))
	_fill("obj", anim["objects"], idx, _apply_obj_row)
	_fill("le", anim["lights"], idx, _apply_light_e_row)
	_fill("lp", anim.get("light_pos", {}), idx, _apply_light_p_row)
	_fill("vis", anim["visible"], idx, _apply_vis_row)
	_fill("mat", anim["mats"], idx, _apply_mat_row)


func _fill(channel: String, data: Dictionary, idx: int, applier: Callable) -> void:
	for name in data.keys():
		var rows: Array = data[name]
		if rows.is_empty():
			continue
		var key := channel + "|" + String(name)
		var p: int = ptr.get(key, -1)
		if p < 0:
			p = 0
			applier.call(name, rows[0], idx)
		while p + 1 < rows.size() and int(rows[p + 1][0]) <= idx:
			p += 1
			applier.call(name, rows[p], idx)
		ptr[key] = p


func _apply_obj_row(name, row: Array, _idx: int) -> void:
	var n: Node3D = res_map.get(name)
	if n == null:
		return
	n.position = c3 * Vector3(row[1], row[2], row[3])
	n.basis = c3 * Basis(Quaternion(row[4], row[5], row[6], row[7])) * c3i
	n.scale = Vector3(row[8], row[10], row[9])


func _apply_light_e_row(name, row: Array, _idx: int) -> void:
	var L: Light3D = light_map.get(name)
	if L != null:
		L.light_energy = float(row[1]) * LIGHT_GAIN


func _apply_light_p_row(name, row: Array, _idx: int) -> void:
	var L: Light3D = light_map.get(name)
	if L != null:
		L.global_position = c3 * Vector3(row[1], row[2], row[3])


func _apply_vis_row(name, row: Array, _idx: int) -> void:
	var n: Node3D = vis_map.get(name)
	if n != null:
		n.visible = int(row[1]) == 1


func _apply_mat_row(key, row: Array, _idx: int) -> void:
	var t: Dictionary = mat_targets.get(key)
	if t == null:
		return
	var is_color: bool = bool(t["meta"].get("is_color", false))
	var prop := String(t["prop"])
	if is_color:
		if prop == "emission" and row.size() >= 4:
			var col := Color(row[1], row[2], row[3])
			for m in t["mats"]:
				(m as StandardMaterial3D).emission = col
	else:
		var val := float(row[1])
		for m in t["mats"]:
			var sm: StandardMaterial3D = m as StandardMaterial3D
			if sm == null:
				continue
			match prop:
				"emission_energy":
					_set_first(sm, ["emission_energy_multiplier", "emission_energy", "emission_strength"],
							 val * EMIT_GAIN)
				"albedo_color":
					_set_first(sm, ["albedo_color", "base_color"],
							 Color(val, val, val))


# ================================================================ capture
func _capture(f0: int, f1: int, outdir: String) -> void:
	DirAccess.make_dir_recursive_absolute(outdir)
	var t0 := Time.get_ticks_msec()
	var done := 0
	var skipped := 0
	for f in range(f0, f1 + 1):
		var p := "%s/frame_%04d.png" % [outdir, f]
		if FileAccess.file_exists(p):
			skipped += 1
			continue
		_apply_frame(f)
		# two post-draws guarantee a frame rendered WITH this state was drawn
		await RenderingServer.frame_post_draw
		await RenderingServer.frame_post_draw
		var img := get_viewport().get_texture().get_image()
		img.save_png(p)
		done += 1
		if done % 120 == 0:
			var el := (Time.get_ticks_msec() - t0) / 1000.0
			var rate := done / maxf(el, 0.001)
			print("capture %d/%d  (%.1f fps captured, eta %.0fs, skipped %d)"
				% [f, f1, rate, (f1 - f) / maxf(rate, 0.001), skipped])
	print("CAPTURE: %d written, %d skipped (already present)" % [done, skipped])


func _test_frame(f: int, outdir: String) -> void:
	DirAccess.make_dir_recursive_absolute(outdir)
	_apply_frame(f)
	for _i in 6:   # let fog/shadows settle before grabbing
		await RenderingServer.frame_post_draw
	var img := get_viewport().get_texture().get_image()
	var p := "%s/test_f%04d.png" % [outdir, f]
	img.save_png(p)
	print("TEST FRAME %d -> %s (%dx%d)" % [f, p, img.get_width(), img.get_height()])


# ================================================================ validate
func _validate() -> void:
	_apply_frame(PREVIEW_FRAME)
	var missing := []
	for n in sd.get("animated_objects", []):
		if not res_map.has(n):
			missing.append(n)
	print("VALIDATE: res_map=%d vis=%d lights=%d mats=%d mat_targets=%d unmatched_mat_anim=%d"
		% [res_map.size(), vis_map.size(), light_map.size(), mat_map.size(),
		   mat_targets.size(), unmatched_mat_anim])
	if not missing.is_empty():
		print("  MISSING nodes (%d): %s" % [missing.size(), missing.slice(0, 12)])
	# property diagnostics
	for m in mat_map.values():
		var sm := (m as Array)[0] as StandardMaterial3D
		if sm != null:
			print("  sample material '%s': albedo=%s emission_energy=%s"
				% [sm.resource_name,
				   _first_present(sm, ["albedo_color", "base_color"]),
				   _first_present(sm, ["emission_energy_multiplier", "emission_energy", "emission_strength"])])
			break
	print("VALIDATE OK")


# ================================================================ helpers
func _find_node(name: String) -> Node3D:
	if node_map.has(name):
		return node_map[name]
	var k := _norm(name)
	if norm_map.has(k):
		return norm_map[k]
	return null


func _norm(s: String) -> String:
	var out := ""
	for ch in s:
		if ch.to_lower() >= "a" and ch.to_lower() <= "z" or ch.to_lower() >= "0" and ch.to_lower() <= "9":
			out += ch.to_lower()
	return out


func _has_prop(obj: Object, prop: String) -> bool:
	var cls := obj.get_class()
	if not _prop_cache.has(cls):
		var set := {}
		for p in ClassDB.class_get_property_list(cls):
			set[String(p["name"])] = true
		_prop_cache[cls] = set
	return _prop_cache[cls].has(prop)


func _set_first(obj: Object, props: Array, value: Variant) -> bool:
	for p in props:
		if _has_prop(obj, String(p)):
			obj.set(p, value)
			return true
	return false


func _first_present(obj: Object, props: Array) -> String:
	for p in props:
		if _has_prop(obj, String(p)):
			return String(p)
	return "<none>"