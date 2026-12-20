"""export_godot.py -- Blender headless CPU export for the Godot realtime
port (2026-12-19, user decision: "switch to godot ... realtime capture").

Godot cannot read .blend natively -- every "blend import" tool (blender2godot,
the old Godot-Blender-Tools) shells out to Blender and converts to glTF, so
this script IS the import: it converts the scene and bakes every animated
value at the CAPTURE rate.

Outputs (SC\\godot\\assets\\):
  metro_sequence.glb  static geometry + hierarchy + approximate PBR
                      (procedural node setups do not survive ANY engine
                      import; scene.json carries a flat PBR approximation
                      per material for the Godot side to apply)
  anim.json           per-frame state at 60 fps (user: "lets go for 60 fps"):
                      camera world TRS, animated-object local TRS, light
                      energies, visibility flags, animated material inputs.
                      Sparse (only-change) rows; the Godot side forward-fills.
                      60 fps sampling uses Blender subframe evaluation, so it
                      is the scene's OWN interpolation -- exact, not a guess.
  scene.json          light static params (pos/rot/type/color/energy), camera
                      lens->vfov + clip, world fog/background params, material
                      approximation map, animated-material-input metadata.

Timing: source animation is 24 fps (1530 frames = 63.75 s). Output is
3825 frames @ 60 fps = the SAME 63.75 s, so the existing audio track
(time-based, 48 kHz) stays sample-exact -- no audio rebuild needed.

Run: "C:\\Program Files\\Blender Foundation\\Blender 5.2\\blender.exe"
     --background --python export_godot.py
CPU-only (no rendering) -- safe while the model server runs.
"""
import bpy
import json
import math
import os
import re
import time

SC = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(SC, "godot", "assets")
BLEND = os.path.join(SC, "metro_sequence.blend")

SRC_FPS = 24
N_SRC = 1530                       # scene frames 1..1530
CAPTURE_FPS = 60                   # user decision 2026-12-19
N_OUT = int(round(N_SRC / SRC_FPS * CAPTURE_FPS))   # 3825
RES = (1920, 1080)

os.makedirs(ASSETS, exist_ok=True)
t_start = time.time()
bpy.ops.wm.open_mainfile(filepath=BLEND)
sc = bpy.context.scene


def iter_fcurves(action):
    """Blender 5.2: slotted actions only."""
    out = []
    try:
        for layer in action.layers:
            for strip in layer.strips:
                for cb in strip.channelbags:
                    out.extend(cb.fcurves)
    except Exception:
        pass
    return out


# ---------------------------------------------------------------- pre-pass
# 1. FONT -> MESH (glTF has no text objects; materials carry over)
fonts = [o for o in bpy.data.objects if o.type == 'FONT']
if fonts:
    for o in bpy.data.objects:
        try:
            o.select_set(False)
        except Exception:
            pass
    for o in fonts:
        o.select_set(True)
    bpy.context.view_layer.objects.active = fonts[0]
    try:
        with bpy.context.temp_override(selected_editable_objects=fonts,
                                       active_object=fonts[0]):
            bpy.ops.object.convert(target='MESH')
        print("PREPASS fonts converted: %d" % len(fonts), flush=True)
    except Exception as e:
        print("PREPASS font convert FAILED: %r" % (e,), flush=True)

# 2. Camera: unparent but KEEP the world transform (the Godot camera is
#    top-level and gets world transforms straight from anim.json).
cam = bpy.data.objects.get("Cam")
if cam is None:
    cams = [o for o in bpy.data.objects if o.type == 'CAMERA']
    cam = cams[0]
saved_world = cam.matrix_world.copy()
if cam.parent is not None:
    cam.parent = None
    cam.matrix_world = saved_world
    print("PREPASS camera unparented (world baked)", flush=True)

# ---------------------------------------------------------------- scene.json
# camera lens -> vertical FOV (Blender AUTO sensor fit: the LARGER image
# dimension uses sensor_width; landscape => vertical extent = sensor*res_y/res_x)
cd = cam.data
if cd.sensor_fit == 'VERTICAL':
    v_sensor = cd.sensor_width
elif cd.sensor_fit == 'HORIZONTAL':
    v_sensor = cd.sensor_width * RES[1] / RES[0]
else:  # AUTO
    v_sensor = cd.sensor_width * (RES[1] / RES[0] if RES[0] >= RES[1] else 1.0)
cam_params = {"lens": round(cd.lens, 2),
              "vfov_deg": round(math.degrees(2.0 * math.atan(v_sensor / 2.0 / cd.lens)), 3),
              "clip_start": round(cd.clip_start, 4),
              "clip_end": round(cd.clip_end, 1)}

# world fog + background (Blender world VolumeScatter -> Godot volumetric fog)
fog = {"density": 0.0, "color": [0.5, 0.5, 0.5], "anisotropy": 0.0,
       "background": {"color": [0.0, 0.0, 0.0], "strength": 0.0}}
w = sc.world
if w and w.node_tree:
    for n in w.node_tree.nodes:
        if n.type == 'VOLUME_SCATTER':
            for sock, key in (("Density", "density"), ("Anisotropy", "anisotropy")):
                try:
                    fog[key] = round(float(n.inputs[sock].default_value), 5)
                except Exception:
                    pass
            try:
                fog["color"] = [round(c, 3) for c in n.inputs["Color"].default_value[:3]]
            except Exception:
                pass
        elif n.type == 'BACKGROUND':
            try:
                fog["background"] = {
                    "color": [round(c, 3) for c in n.inputs["Color"].default_value[:3]],
                    "strength": round(float(n.inputs["Strength"].default_value), 4)}
            except Exception:
                pass

# lights: static params (world position + rotation; energies are per-frame)
lights_out = []
for o in bpy.data.objects:
    if o.type != 'LIGHT':
        continue
    L = o.data
    loc, rot, _s = o.matrix_world.decompose()
    rec = {"name": o.name, "blender_type": L.type,
           "pos": [round(c, 3) for c in loc],
           # quaternion in x,y,z,w order (explicit attrs -- mathutils
           # iteration order is w,x,y,z and the two engines disagree on
           # euler conventions; a quaternion is unambiguous)
           "rot_quat": [round(rot.x, 5), round(rot.y, 5),
                        round(rot.z, 5), round(rot.w, 5)],
           "color": [round(c, 3) for c in L.color],
           "energy": round(L.energy, 2)}
    # An explicit per-light shadow request (set by fix_tunnels.py on the tunnel
    # lights). Godot's default rule is an ENERGY THRESHOLD -- a dim light casts no
    # shadow -- so without this the tunnel lights would pass straight through the
    # train body and light the carriage interior. A dim light still has to
    # occlude; the threshold is a performance heuristic, not a lighting rule.
    if o.get("force_shadow"):
        rec["force_shadow"] = True
    if L.type == 'POINT':
        rec["radius"] = round(L.shadow_soft_size, 3)
    elif L.type == 'SPOT':
        rec["spot_size"] = round(L.spot_size, 4)     # FULL cone angle, rad
        rec["spot_blend"] = round(L.spot_blend, 3)
        rec["radius"] = round(L.shadow_soft_size, 3)
    elif L.type == 'AREA':
        rec["area_size"] = round(getattr(L, 'size', 0.0), 3)
        rec["area_size_y"] = round(getattr(L, 'size_y', getattr(L, 'size', 0.0)), 3)
        rec["shape"] = str(getattr(L, 'shape', 'SQUARE'))
    lights_out.append(rec)

# materials: flat PBR approximation (procedural sockets -> their default
# values; has_image=True means the glb already carries a real texture and
# the Godot side must NOT override it)
mats_out = {}
for m in bpy.data.materials:
    if m.users == 0:
        continue
    info = {"albedo": None, "metallic": 0.0, "roughness": 0.5,
            "emission": None, "has_image": False, "alpha": 1.0,
            "blend": "OPAQUE", "use_nodes": bool(m.node_tree),
            "emission_nodes": []}
    nt = m.node_tree
    if nt:
        emis_nodes = []
        for n in nt.nodes:
            if n.type == 'TEX_IMAGE' and n.image:
                info["has_image"] = True
            if n.type == 'EMISSION':
                # standalone Emission node: the glTF exporter CANNOT trace it
                # into a Principled BSDF, so the glb LOSES this emission.
                # Record colour + strength here so the Godot side can re-apply
                # it (strength is per-frame in anim.json when animated).
                try:
                    emis_nodes.append({
                        "name": n.name,
                        "color": [round(c, 3) for c in
                                  n.inputs["Color"].default_value[:3]],
                        "strength": round(float(
                            n.inputs["Strength"].default_value), 2)})
                except Exception:
                    pass
            if n.type == 'BSDF_PRINCIPLED':
                try:
                    info["albedo"] = [round(c, 3) for c in
                                      n.inputs["Base Color"].default_value[:3]]
                    info["metallic"] = round(n.inputs["Metallic"].default_value, 3)
                    info["roughness"] = round(n.inputs["Roughness"].default_value, 3)
                    info["alpha"] = round(n.inputs["Alpha"].default_value, 3)
                    if "Transmission Weight" in n.inputs:
                        info["transmission"] = round(
                            n.inputs["Transmission Weight"].default_value, 3)
                    ei = n.inputs["Emission Strength"].default_value
                    if ei > 0:
                        info["emission"] = {
                            "color": [round(c, 3) for c in
                                      n.inputs["Emission Color"].default_value[:3]],
                            "strength": round(ei, 2)}
                except Exception:
                    pass
        info["emission_nodes"] = emis_nodes
        if info["alpha"] < 1.0:
            info["blend"] = "ALPHA"
    mats_out[m.name] = info

# animated material inputs (drivers / keyframed node values) -- the flicker
# cascade and phone pulse may live here rather than in light energies.
SOCK_RE = re.compile(r'nodes\["([^"]+)"\]\.inputs\[(\d+)\]')
mat_anim = {}
for m in bpy.data.materials:
    nt = m.node_tree
    if not nt or not nt.animation_data:
        continue
    ad = nt.animation_data
    paths = set()
    if ad.action:
        for fc in iter_fcurves(ad.action):
            paths.add(fc.data_path)
    for drv in ad.drivers:
        paths.add(drv.data_path)
    for p in paths:
        if "default_value" not in p:
            continue
        mm = SOCK_RE.search(p)
        if not mm:
            continue
        node = nt.nodes.get(mm.group(1))
        if node is None:
            continue
        try:
            sock = node.inputs[int(mm.group(2))]
        except (IndexError, ValueError):
            continue
        key = "%s|%s|%s" % (m.name, node.name, sock.name)
        mat_anim[key] = {"mat": m.name, "node": node.name,
                         "node_type": node.type, "input": sock.name,
                         "is_color": sock.type == 'RGBA',
                         "principled": node.type == 'BSDF_PRINCIPLED'}

# animated objects (transform action / NLA / drivers), visibility-animated
# objects, and the full light list (energies sampled for ALL lights -- drivers
# are opaque and frame_set evaluates them regardless).
TF_PATHS = ("location", "rotation_euler", "rotation_quaternion", "scale")
anim_objs = []
vis_objs = []
for o in bpy.data.objects:
    if o is cam:
        continue
    ad = o.animation_data
    if not ad:
        continue
    has_tf = False
    has_hide = False
    if ad.action:
        for fc in iter_fcurves(ad.action):
            if fc.data_path in TF_PATHS:
                has_tf = True
            if "hide_render" in fc.data_path or "hide_viewport" in fc.data_path:
                has_hide = True
    if not has_tf:
        for drv in ad.drivers:
            if drv.data_path in TF_PATHS:
                has_tf = True
    if not has_hide:
        for drv in ad.drivers:
            if "hide_render" in drv.data_path or "hide_viewport" in drv.data_path:
                has_hide = True
    nla = bool(ad.nla_tracks and any(t.strips for t in ad.nla_tracks))
    if has_tf or nla:
        anim_objs.append((o.name, o))
    if has_hide:
        vis_objs.append((o.name, o))

scene_json = {"capture_fps": CAPTURE_FPS, "src_fps": SRC_FPS,
              "frames_src": N_SRC, "frames_out": N_OUT,
              "res": list(RES), "camera": cam_params, "fog": fog,
              "lights": lights_out, "materials": mats_out,
              "mat_anim": mat_anim,
              "animated_objects": [n for n, _ in anim_objs],
              "visibility_objects": [n for n, _ in vis_objs]}

# ---------------------------------------------------------------- anim.json
R = 4
cam_rows = []
obj_rows = {n: [] for n, _ in anim_objs}
light_rows = {L["name"]: [] for n, L in ((i, L) for i, L in enumerate(lights_out))}
light_pos_rows = {L["name"]: [] for L in lights_out}
vis_rows = {n: [] for n, _ in vis_objs}
mat_rows = {k: [] for k in mat_anim}
light_obj = {o.name: o for o in bpy.data.objects if o.type == 'LIGHT'}


def q(v):
    return round(float(v), R)


print("SAMPLING %d frames @ %d fps (source %d fps, subframe-exact)..."
      % (N_OUT, CAPTURE_FPS, SRC_FPS), flush=True)
t_sample = time.time()
for i in range(1, N_OUT + 1):
    bf = min(1.0 + (i - 1) * (SRC_FPS / CAPTURE_FPS), float(N_SRC))
    sc.frame_set(int(bf), subframe=bf - int(bf))
    # camera (world; unparented in the pre-pass)
    loc, quo, _cs = cam.matrix_world.decompose()
    cam_rows.append([q(loc.x), q(loc.y), q(loc.z),
                     q(quo.x), q(quo.y), q(quo.z), q(quo.w)])
    # animated objects: local TRS, sparse (only when changed)
    for n, o in anim_objs:
        l, qq, s = o.matrix_local.decompose()
        row = [q(l.x), q(l.y), q(l.z), q(qq.x), q(qq.y), q(qq.z), q(qq.w),
               q(s.x), q(s.y), q(s.z)]
        rows = obj_rows[n]
        if not rows or rows[-1][1:] != row:
            rows.append([i - 1] + row)
    # light energies (sparse)
    for n, o in light_obj.items():
        v = q(o.data.energy)
        rows = light_rows[n]
        if not rows or rows[-1][1] != v:
            rows.append([i - 1, v])
    # light WORLD positions (sparse) -- 20 of 38 lights are parented to
    # TrainRoot and ride the train (probe_parents.py, 2026-12-19); the Godot
    # side places lights top-level and forward-fills these rows.
    for n, o in light_obj.items():
        t = o.matrix_world.translation
        row = [q(t.x), q(t.y), q(t.z)]
        rows = light_pos_rows[n]
        if not rows or rows[-1][1:] != row:
            rows.append([i - 1] + row)
    # visibility (sparse; stored as VISIBLE flag)
    for n, o in vis_objs:
        v = 0 if o.hide_render else 1
        rows = vis_rows[n]
        if not rows or rows[-1][1] != v:
            rows.append([i - 1, v])
    # animated material inputs
    for k, meta in mat_anim.items():
        nt = bpy.data.materials[meta["mat"]].node_tree
        sock = nt.nodes[meta["node"]].inputs[meta["input"]]
        val = sock.default_value
        row = ([q(c) for c in val] if meta["is_color"] else [q(val)])
        rows = mat_rows[k]
        if not rows or rows[-1][1:] != row:
            rows.append([i - 1] + row)
    if i % 400 == 0 or i == N_OUT:
        print("  sampled %d/%d (%.0fs)" % (i, N_OUT, time.time() - t_sample),
              flush=True)

anim_json = {"capture_fps": CAPTURE_FPS, "frames": N_OUT,
             "camera": cam_rows, "objects": obj_rows, "lights": light_rows,
             "light_pos": light_pos_rows,
             "visible": vis_rows, "mats": mat_rows}

# ---------------------------------------------------------------- glb export
glb_path = os.path.join(ASSETS, "metro_sequence.glb")
kwargs = dict(filepath=glb_path, export_format='GLB', export_apply=True,
              export_cameras=False, export_lights=False,
              export_animations=False, export_yup=True,
              export_image_format='AUTO', export_materials='EXPORT',
              export_normals=True, export_tangents=True,
              export_skins=False, export_morph=False)
try:
    bpy.ops.export_scene.gltf(**kwargs)
    print("GLB exported (full kwargs)", flush=True)
except TypeError as e:
    print("GLB kwargs rejected (%s) -- retrying minimal" % (e,), flush=True)
    bpy.ops.export_scene.gltf(filepath=glb_path, export_format='GLB',
                              export_apply=True)

# ---------------------------------------------------------------- write + verify
anim_path = os.path.join(ASSETS, "anim.json")
scene_path = os.path.join(ASSETS, "scene.json")
with open(anim_path, "w", encoding="utf-8") as f:
    json.dump(anim_json, f, separators=(",", ":"))
with open(scene_path, "w", encoding="utf-8") as f:
    json.dump(scene_json, f, separators=(",", ":"))

# READ-BACK verification (rule: verify the artifact, not the buffer)
with open(anim_path, encoding="utf-8") as f:
    a = json.load(f)
with open(scene_path, encoding="utf-8") as f:
    s = json.load(f)
assert len(a["camera"]) == N_OUT, "camera rows %d != %d" % (len(a["camera"]), N_OUT)
assert len(s["lights"]) == len(lights_out)
print("READ-BACK OK: camera=%d objs=%d lights=%d light_pos=%d vis=%d mat_anim=%d"
      % (len(a["camera"]), len(a["objects"]), len(a["lights"]),
         len(a["light_pos"]), len(a["visible"]), len(a["mats"])), flush=True)
for p in (glb_path, anim_path, scene_path):
    print("  %-28s %8.2f MB" % (os.path.basename(p),
                                os.path.getsize(p) / 1e6), flush=True)
print("EXPORT DONE in %.1f min" % ((time.time() - t_start) / 60.0), flush=True)