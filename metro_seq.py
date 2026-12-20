"""
metro_seq.py -- builds the horror metro cinematic sequence scene + animation.
Standalone: run headless to produce metro_sequence.blend for GPU rendering.

    blender --background --python metro_seq.py

Layout (metres, world space):
  platform   x in [0, 5],   y in [-40, 40], top z=0     (80 m long)
  trough     x in [-4.2,0], floor z=-1.1
  rails      x=-1.3 and x=-2.7
  train      platform-side face x=-0.15, far x=-3.05, floor z=0, ceil z=2.25
    car A    y in [-20, -2]   (18 m)  -- camera boards here
    car B    y in [-1.5, 16.5](18 m)
  camera     POV eye height 1.65, walks the platform then the carriage aisle
"""
import bpy
import bmesh
import math
import os
import random
from mathutils import Vector, Euler

random.seed(7)

# ---------------------------------------------------------------- layout ----
PLAT_X0, PLAT_X1 = 0.0, 5.0
PLAT_Y0, PLAT_Y1 = -64.0, 64.0      # 128 m platform (5-car train + tunnels)
TROUGH_X0 = -4.2
TRAIN_FACE_X = -0.15          # platform-side exterior face
TRAIN_FAR_X = -3.05           # far exterior face
CAR_LEN, GANG_W, N_CARS = 18.0, 0.5, 5
CAR_Y0S = [-46.0 + i * (CAR_LEN + GANG_W) for i in range(N_CARS)]
CAR_Y1S = [y + CAR_LEN for y in CAR_Y0S]
TRAIN_FLOOR_Z = 0.0
TRAIN_CEIL_Z = 2.25
IN_WALL_NEAR = -0.26          # interior face of platform-side wall (thin skin)
IN_WALL_FAR = -2.94           # interior face of far wall (thin skin)
AISLE_X = -1.60               # camera walks the aisle here
BOARD_DOOR_Y = -37.0          # car 1 centre door (camera boards here)
SIL_TRAIN = (-1.60, -41.5, 0.0)   # wraith: far end of car 5, before the cab

FPS = 24
FRAME_END = 1530              # 81 s


def _car_doors(ci):
    """Platform-side door centres for car index ci (0-based)."""
    y0 = CAR_Y0S[ci]
    if ci == 0:
        return [BOARD_DOOR_Y]          # single centre double-leaf door
    return [y0 + 4.5, y0 + 13.5]       # two door pairs, closed for the ride


# ------------------------------------------------------------- helpers ------
def _new_mat(name):
    m = bpy.data.materials.get(name)
    if m is not None:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (600, 0)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.location = (300, 0)
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])
    return m, nt, b


def _noise(nt, scale, detail, loc=(-600, 0)):
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = scale
    n.inputs["Detail"].default_value = detail
    n.location = loc
    return n


def _ramp(nt, pos0, pos1, loc):
    r = nt.nodes.new("ShaderNodeValToRGB")
    r.color_ramp.elements[0].position = pos0
    r.color_ramp.elements[1].position = pos1
    r.location = loc
    return r


def _box(name, loc, size, mat=None, rot=(0, 0, 0)):
    bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.scale = (size[0] / 2.0, size[1] / 2.0, size[2] / 2.0)
    if mat is not None:
        o.data.materials.append(mat)
    return o


def _cyl(name, loc, r, depth, mat=None, rot=(0, 0, 0), verts=20):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=r, depth=depth,
                                        location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    if mat is not None:
        o.data.materials.append(mat)
    return o


def _sphere(name, loc, r, mat=None, scale=(1, 1, 1)):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=18,
                                         ring_count=12)
    o = bpy.context.active_object
    o.name = name
    o.scale = scale
    if mat is not None:
        o.data.materials.append(mat)
    return o


def _area_light(name, loc, energy, color, size=1.0, size_y=None, rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "AREA")
    ld.energy = energy
    ld.color = color
    if size_y is not None:
        ld.shape = "RECTANGLE"
        ld.size = size
        ld.size_y = size_y
    else:
        ld.size = size
    o = bpy.data.objects.new(name, ld)
    o.location = loc
    o.rotation_euler = Euler(rot)
    bpy.context.collection.objects.link(o)
    return o


def _point_light(name, loc, energy, color, radius=0.15):
    ld = bpy.data.lights.new(name, "POINT")
    ld.energy = energy
    ld.color = color
    ld.shadow_soft_size = radius
    o = bpy.data.objects.new(name, ld)
    o.location = loc
    bpy.context.collection.objects.link(o)
    return o


def _text(name, body, loc, size, mat, rot=(math.radians(90), 0, 0)):
    bpy.ops.object.text_add(location=loc, rotation=rot)
    o = bpy.context.active_object
    o.name = name
    o.data.body = body
    o.data.size = size
    o.data.extrude = 0.006
    o.data.align_x = "CENTER"
    o.data.align_y = "CENTER"
    o.data.materials.append(mat)
    return o


def _wipe_scene():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.lights,
                 bpy.data.cameras, bpy.data.curves):
        for d in list(coll):
            if d.users == 0:
                coll.remove(d)


def kf(obj, path, frame, index=-1):
    """Insert a keyframe; caller sets the value first."""
    if index is None or index < 0:
        obj.keyframe_insert(data_path=path, frame=frame)
    else:
        obj.keyframe_insert(data_path=path, index=index, frame=frame)


def iter_fcurves(ob):
    """All F-Curves of an object's action, across Blender API versions.
    Blender 5.x removed legacy Action.fcurves in favour of slotted actions
    (action.layers -> strips -> channelbags -> fcurves)."""
    ad = getattr(ob, "animation_data", None)
    action = getattr(ad, "action", None) if ad is not None else None
    if action is None:
        return []
    legacy = getattr(action, "fcurves", None)
    if legacy is not None:
        try:
            return list(legacy)
        except Exception:
            pass
    slot = getattr(ad, "action_slot", None)
    out = []
    for layer in getattr(action, "layers", ()):
        for strip in layer.strips:
            bags = []
            if slot is not None and hasattr(strip, "channelbag"):
                try:
                    cb = strip.channelbag(slot)
                    if cb is not None:
                        bags.append(cb)
                except Exception:
                    pass
            if not bags:
                bags = list(getattr(strip, "channelbags", ()) or ())
            for cb in bags:
                out.extend(cb.fcurves)
    return out


# ------------------------------------------------------------ materials -----
def make_floor_mat():
    m, nt, b = _new_mat("MetroFloor")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1000, 0)
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (-700, 200)
    brick.inputs["Scale"].default_value = 1.6
    brick.inputs["Mortar Size"].default_value = 0.014
    brick.inputs["Color1"].default_value = (0.26, 0.185, 0.13, 1)   # warm terracotta
    brick.inputs["Color2"].default_value = (0.19, 0.135, 0.10, 1)   # clay variation
    brick.inputs["Mortar"].default_value = (0.045, 0.04, 0.038, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    dirt = _noise(nt, 0.45, 8, (-700, -100))
    nt.links.new(tc.outputs["Object"], dirt.inputs["Vector"])
    dirt_r = _ramp(nt, 0.42, 0.62, (-500, -100))
    nt.links.new(dirt.outputs["Fac"], dirt_r.inputs["Fac"])
    mix_dirt = nt.nodes.new("ShaderNodeMix")
    mix_dirt.data_type = "RGBA"
    mix_dirt.location = (-250, 100)
    nt.links.new(dirt_r.outputs["Color"], mix_dirt.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix_dirt.inputs[6])
    mix_dirt.inputs[7].default_value = (0.045, 0.042, 0.038, 1)
    # puddles: broader coverage so they actually read on camera; the
    # roughness mix below already drops them to ~0.02 (mirror) so they catch
    # the fluorescent reflections once there is enough water on the floor
    pud = _noise(nt, 0.22, 4, (-700, -350))
    nt.links.new(tc.outputs["Object"], pud.inputs["Vector"])
    pud_r = _ramp(nt, 0.48, 0.56, (-500, -350))
    nt.links.new(pud.outputs["Fac"], pud_r.inputs["Fac"])
    mix_pud = nt.nodes.new("ShaderNodeMix")
    mix_pud.data_type = "RGBA"
    mix_pud.location = (0, 0)
    nt.links.new(pud_r.outputs["Color"], mix_pud.inputs["Factor"])
    nt.links.new(mix_dirt.outputs[2], mix_pud.inputs[6])
    mix_pud.inputs[7].default_value = (0.012, 0.014, 0.013, 1)
    nt.links.new(mix_pud.outputs[2], b.inputs["Base Color"])
    rgh_n = _noise(nt, 3.0, 6, (-700, -600))
    nt.links.new(tc.outputs["Object"], rgh_n.inputs["Vector"])
    rgh_map = nt.nodes.new("ShaderNodeMapRange")
    rgh_map.location = (-500, -600)
    rgh_map.inputs["To Min"].default_value = 0.40
    rgh_map.inputs["To Max"].default_value = 0.65
    nt.links.new(rgh_n.outputs["Fac"], rgh_map.inputs["Value"])
    mix_r = nt.nodes.new("ShaderNodeMix")
    mix_r.data_type = "FLOAT"
    mix_r.location = (-250, -600)
    nt.links.new(pud_r.outputs["Color"], mix_r.inputs["Factor"])
    nt.links.new(rgh_map.outputs["Result"], mix_r.inputs[2])
    mix_r.inputs[3].default_value = 0.02
    nt.links.new(mix_r.outputs[0], b.inputs["Roughness"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (0, -300)
    bump.inputs["Strength"].default_value = 0.35
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    fine = _noise(nt, 25.0, 4, (-250, -300))
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.location = (150, -300)
    bump2.inputs["Strength"].default_value = 0.05
    nt.links.new(fine.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], b.inputs["Normal"])
    return m


def make_wall_mat(name="MetroWall", base=(0.10, 0.19, 0.145), tile_scale=2.2):
    m, nt, b = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1100, 0)
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-900, -500)
    nt.links.new(tc.outputs["Object"], sep.inputs["Vector"])
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (-800, 300)
    brick.inputs["Scale"].default_value = tile_scale
    brick.inputs["Mortar Size"].default_value = 0.009
    brick.inputs["Color1"].default_value = (*base, 1)
    brick.inputs["Color2"].default_value = (base[0] * 0.82, base[1] * 0.84,
                                            base[2] * 0.88, 1)
    brick.inputs["Mortar"].default_value = (0.035, 0.036, 0.034, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.location = (-950, -100)
    mapn.inputs["Scale"].default_value = (6.0, 6.0, 0.55)
    nt.links.new(tc.outputs["Object"], mapn.inputs["Vector"])
    streak = _noise(nt, 2.2, 8, (-800, -100))
    nt.links.new(mapn.outputs["Vector"], streak.inputs["Vector"])
    streak_r = _ramp(nt, 0.45, 0.68, (-560, -100))
    nt.links.new(streak.outputs["Fac"], streak_r.inputs["Fac"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-300, 250)
    nt.links.new(streak_r.outputs["Color"], mix.inputs["Factor"])
    nt.links.new(brick.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (0.028, 0.03, 0.026, 1)
    zlow = nt.nodes.new("ShaderNodeMapRange")
    zlow.location = (-560, -500)
    zlow.inputs["From Min"].default_value = -1.6
    zlow.inputs["From Max"].default_value = -0.6
    zlow.inputs["To Min"].default_value = 1.0
    zlow.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], zlow.inputs["Value"])
    mild = nt.nodes.new("ShaderNodeMix")
    mild.data_type = "RGBA"
    mild.location = (-60, 200)
    nt.links.new(zlow.outputs["Result"], mild.inputs["Factor"])
    nt.links.new(mix.outputs[2], mild.inputs[6])
    mild.inputs[7].default_value = (0.02, 0.024, 0.018, 1)
    nt.links.new(mild.outputs[2], b.inputs["Base Color"])
    rgh_n = _noise(nt, 4.0, 5, (-560, -750))
    nt.links.new(tc.outputs["Object"], rgh_n.inputs["Vector"])
    rgh_map = nt.nodes.new("ShaderNodeMapRange")
    rgh_map.location = (-320, -750)
    rgh_map.inputs["To Min"].default_value = 0.12
    rgh_map.inputs["To Max"].default_value = 0.38
    nt.links.new(rgh_n.outputs["Fac"], rgh_map.inputs["Value"])
    nt.links.new(rgh_map.outputs["Result"], b.inputs["Roughness"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (0, -250)
    bump.inputs["Strength"].default_value = 0.3
    nt.links.new(brick.outputs["Fac"], bump.inputs["Height"])
    fine = _noise(nt, 30.0, 4, (-250, -400))
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    bump2 = nt.nodes.new("ShaderNodeBump")
    bump2.location = (170, -300)
    bump2.inputs["Strength"].default_value = 0.05
    nt.links.new(fine.outputs["Fac"], bump2.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bump2.inputs["Normal"])
    nt.links.new(bump2.outputs["Normal"], b.inputs["Normal"])
    return m


def make_concrete_mat(name="MetroConcrete", base=(0.115, 0.10, 0.085)):
    # Real PBR scan, not procedural noise. A Mix-node-driven Base Color does
    # NOT survive glTF export -- the exporter writes the socket default and the
    # surface comes out flat 0.8 grey (verified by inspecting the blend).
    # These two names share the builder, so both are routed here.
    if name == "MetroConcrete":
        return make_image_mat(name,
                              _tex("pbr2k/Concrete/color.jpg"),
                              _tex("pbr2k/Concrete/rough.jpg"),
                              _tex("pbr2k/Concrete/normal.jpg"),
                              rough=0.85, metallic=0.0)
    if name == "MetroBallast":
        return make_image_mat(name,
                              _tex("pbr2k/Ballast/color.jpg"),
                              _tex("pbr2k/Ballast/rough.jpg"),
                              _tex("pbr2k/Ballast/normal.jpg"),
                              rough=0.92, metallic=0.0)
    m, nt, b = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-900, 0)
    n1 = _noise(nt, 1.2, 10, (-700, 150))
    nt.links.new(tc.outputs["Object"], n1.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-250, 100)
    mix.inputs["Factor"].default_value = 0.5
    nt.links.new(n1.outputs["Fac"], mix.inputs["Factor"])
    mix.inputs[6].default_value = (*base, 1)
    mix.inputs[7].default_value = (base[0] * 0.5, base[1] * 0.5, base[2] * 0.5, 1)
    mapn = nt.nodes.new("ShaderNodeMapping")
    mapn.location = (-900, -150)
    mapn.inputs["Scale"].default_value = (3.0, 3.0, 0.8)
    nt.links.new(tc.outputs["Object"], mapn.inputs["Vector"])
    stain = _noise(nt, 1.6, 7, (-700, -150))
    nt.links.new(mapn.outputs["Vector"], stain.inputs["Vector"])
    stain_r = _ramp(nt, 0.52, 0.70, (-480, -150))
    nt.links.new(stain.outputs["Fac"], stain_r.inputs["Fac"])
    mix2 = nt.nodes.new("ShaderNodeMix")
    mix2.data_type = "RGBA"
    mix2.location = (-40, 60)
    nt.links.new(stain_r.outputs["Color"], mix2.inputs["Factor"])
    nt.links.new(mix.outputs[2], mix2.inputs[6])
    mix2.inputs[7].default_value = (base[0] * 0.35, base[1] * 0.36,
                                    base[2] * 0.34, 1)
    nt.links.new(mix2.outputs[2], b.inputs["Base Color"])
    vor = nt.nodes.new("ShaderNodeTexVoronoi")
    vor.location = (-700, -450)
    vor.inputs["Scale"].default_value = 55.0
    nt.links.new(tc.outputs["Object"], vor.inputs["Vector"])
    n2 = _noise(nt, 14.0, 8, (-700, -650))
    nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
    mixh = nt.nodes.new("ShaderNodeMix")
    mixh.data_type = "FLOAT"
    mixh.location = (-420, -520)
    mixh.inputs["Factor"].default_value = 0.5
    nt.links.new(vor.outputs["Distance"], mixh.inputs[2])
    nt.links.new(n2.outputs["Fac"], mixh.inputs[3])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (0, -300)
    bump.inputs["Strength"].default_value = 0.4
    nt.links.new(mixh.outputs[0], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    b.inputs["Roughness"].default_value = 0.88
    return m


def make_simple_mat(name, color, rough=0.6, metallic=0.0):
    m, nt, b = _new_mat(name)
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    return m


def make_tactile_mat():
    # Platform tactile strip: the yellow is a SAFETY marking, so a flat colour
    # is both correct and export-safe. The procedural Mix below did not survive
    # glTF (flat 0.8 grey), and the studs were bump-only anyway.
    m = make_simple_mat("MetroTactile", (0.62, 0.44, 0.05), rough=0.62)
    return m


def _make_tactile_mat_procedural():
    m, nt, b = _new_mat("MetroTactile")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    wear = _noise(nt, 5.0, 7, (-600, 100))
    nt.links.new(tc.outputs["Object"], wear.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-250, 0)
    mix.inputs["Factor"].default_value = 0.5
    nt.links.new(wear.outputs["Fac"], mix.inputs["Factor"])
    mix.inputs[6].default_value = (0.62, 0.44, 0.05, 1)   # stronger safety yellow
    mix.inputs[7].default_value = (0.24, 0.17, 0.03, 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.62
    studs = nt.nodes.new("ShaderNodeTexVoronoi")
    studs.location = (-600, -300)
    studs.inputs["Scale"].default_value = 34.0
    nt.links.new(tc.outputs["Object"], studs.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (0, -200)
    bump.inputs["Strength"].default_value = 0.5
    nt.links.new(studs.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_ceiling_panel_mat():
    m, nt, b = _new_mat("MetroCeilingPanel")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    brick = nt.nodes.new("ShaderNodeTexBrick")
    brick.location = (-500, 150)
    brick.inputs["Scale"].default_value = 5.0
    brick.inputs["Mortar Size"].default_value = 0.015
    brick.inputs["Color1"].default_value = (0.045, 0.048, 0.05, 1)
    brick.inputs["Color2"].default_value = (0.035, 0.038, 0.04, 1)
    brick.inputs["Mortar"].default_value = (0.012, 0.012, 0.013, 1)
    nt.links.new(tc.outputs["Object"], brick.inputs["Vector"])
    nt.links.new(brick.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.55
    b.inputs["Roughness"].default_value = 0.5
    perf = nt.nodes.new("ShaderNodeTexVoronoi")
    perf.location = (-500, -250)
    perf.inputs["Scale"].default_value = 140.0
    nt.links.new(tc.outputs["Object"], perf.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-150, -150)
    bump.inputs["Strength"].default_value = 0.25
    nt.links.new(perf.outputs["Distance"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_rail_mat():
    # Scratched dark steel PBR: rail heads are polished bare steel and the web
    # is oxidised, which a noise ramp could not convey and glTF dropped anyway.
    return make_image_mat("MetroRail",
                          _tex("pbr2k/Rail/color.jpg"),
                          _tex("pbr2k/Rail/rough.jpg"),
                          _tex("pbr2k/Rail/normal.jpg"),
                          rough=0.45, metallic=0.75)


def _make_rail_mat_procedural():
    m, nt, b = _new_mat("MetroRail")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    n = _noise(nt, 6.0, 8, (-600, 0))
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-200, 0)
    nt.links.new(n.outputs["Fac"], mix.inputs["Factor"])
    mix.inputs[6].default_value = (0.28, 0.28, 0.30, 1)
    mix.inputs[7].default_value = (0.16, 0.07, 0.03, 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.85
    rgh = nt.nodes.new("ShaderNodeMapRange")
    rgh.location = (-200, -300)
    rgh.inputs["To Min"].default_value = 0.25
    rgh.inputs["To Max"].default_value = 0.75
    nt.links.new(n.outputs["Fac"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], b.inputs["Roughness"])
    return m


def make_rail_head_mat():
    m, nt, b = _new_mat("MetroRailHead")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    n = _noise(nt, 10.0, 6, (-600, 0))
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    rgh = nt.nodes.new("ShaderNodeMapRange")
    rgh.location = (-300, 0)
    rgh.inputs["To Min"].default_value = 0.10
    rgh.inputs["To Max"].default_value = 0.30
    nt.links.new(n.outputs["Fac"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], b.inputs["Roughness"])
    b.inputs["Base Color"].default_value = (0.55, 0.55, 0.57, 1)
    b.inputs["Metallic"].default_value = 1.0
    return m


def make_train_mat():
    """Train EXTERIOR skin: a real scratched-aluminium PBR scan (user
    2026-12-19: "give train outside a good metal texture as well").

    This used to be a procedural pale-green enamel + rust ramp driven by Object
    coordinates. That had two problems: it needed the bake pass to survive
    glTF export, and when the bake pass was skipped it exported as the flat
    0.8 grey glTF default -- the featureless grey train in the rendered frames.
    An image material exports directly, so it cannot be lost that way."""
    # metallic is deliberately NOT 1.0. Godot's WorldEnvironment runs with
    # ambient_light_source = BG_COLOR (main.gd:254) -- there is no IBL/sky in
    # this scene -- and a fully metallic surface has no diffuse lobe, so it
    # reflects nothing and renders near-BLACK. 0.55 keeps a strong metal read
    # (specular sheen off the 25 area lights + the normal-mapped scratches)
    # while retaining enough diffuse to stay visible in the dark tunnel.
    # 2026-12-19: swapped the scratched-aluminium scan for WHITE ENAMEL METAL
    # (user: "i'd also like enamel at the outside of the train with blood
    # splatters"). Enamel is paint over steel, i.e. a DIELECTRIC: metallic stays
    # low and the sheen comes from a low roughness, not from metal reflectance.
    # Keeping metallic low is also what renders here -- with no IBL in the Godot
    # scene a high metallic value has no diffuse lobe and goes near-black.
    # 2026-12-19: FINE-SCRATCHED BRUSHED STEEL, per the user's named pick
    # ("for train outer use fine-scratched-brushed-steel-pbr-2k"). This replaces
    # the white enamel of the previous attempt -- brushed steel is directional
    # metal with a satin sheen, not paint.
    # metallic stays at 0.55 rather than 1.0 for the same reason as before: Godot
    # runs with ambient_light_source = BG_COLOR (main.gd) and there is no IBL in
    # this scene, so a fully metallic surface has no diffuse lobe and renders
    # near-BLACK. 0.55 keeps the metal read and enough diffuse to be visible.
    return make_image_mat("MetroTrain",
                          _tex("pbr2k/TrainSteel/color.jpg"),
                          _tex("pbr2k/TrainSteel/rough.jpg"),
                          _tex("pbr2k/TrainSteel/normal.jpg"),
                          rough=0.32, metallic=0.55)


def make_seat_fabric_mat():
    """Charcoal woven-fabric PBR scan for the seat pads.

    Was a procedural charcoal + teal/yellow voronoi dot pattern. That read as
    coloured confetti rather than upholstery at render distance, and the Mix
    node driving Base Color exported as flat 0.8 grey. A real woven-fabric scan
    gives the weave and the grime for free and exports directly."""
    # SeatFabricLight = grey-mesh-fabric, MEASURED at mean luminance 0.536.
    # The previous charcoal-woven-fabric measured 0.305 and, inside a dim
    # tunnel-lit carriage, read as a black box ("even seats are black now").
    # The luminance was measured from the texture pixels rather than inferred
    # from the filename -- that is how a "charcoal" map got picked for a scene
    # that is already dark.
    # 2026-12-19: the seats were never BROKEN -- verified in the built blend,
    # MetroSeatFabric is in the GLB (baseTex 49, 1.18 MB), all 472 seat meshes
    # have UV layers, and the measured span (u=1.16 v=1.22 on a ~0.5 m pan at a
    # 0.45 m tile) is arithmetically correct. The problem was the SCAN: a fine
    # near-zero-contrast grey mesh weave renders as flat grey at seat size in a
    # dim carriage, i.e. it reads as "texture missing".
    # Replaced with a generated bold PRINTED pattern (make_seat_fabric.py, the
    # user's Ventura reference) for colour, while keeping the scanned rough.jpg /
    # normal.jpg -- a print sits ON a woven substrate, so the real weave maps
    # still supply the micro-relief the print does not have.
    return make_image_mat("MetroSeatFabric",
                          _tex("pbr2k/SeatVentura/color.jpg"),
                          _tex("pbr2k/SeatFabricLight/rough.jpg"),
                          _tex("pbr2k/SeatFabricLight/normal.jpg"),
                          rough=0.92, metallic=0.0)


def _make_seat_fabric_mat_procedural():
    m, nt, b = _new_mat("MetroSeatFabric")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1000, 0)
    # base charcoal with weave noise
    weave = _noise(nt, 220.0, 4, (-700, 200))
    nt.links.new(tc.outputs["Object"], weave.inputs["Vector"])
    base = nt.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    base.location = (-450, 200)
    base.inputs["Factor"].default_value = 0.25
    nt.links.new(weave.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.085, 0.105, 0.135, 1)   # blue-grey (ref)
    base.inputs[7].default_value = (0.13, 0.15, 0.18, 1)      # weave highlight
    # dot pattern: voronoi cells tinted teal / yellow
    dots = nt.nodes.new("ShaderNodeTexVoronoi")
    dots.location = (-700, -100)
    dots.inputs["Scale"].default_value = 60.0
    nt.links.new(tc.outputs["Object"], dots.inputs["Vector"])
    dot_r = _ramp(nt, 0.0, 0.18, (-480, -100))
    nt.links.new(dots.outputs["Distance"], dot_r.inputs["Fac"])
    # random per-cell colour (teal vs yellow) via white-noise on cell id
    cellid = nt.nodes.new("ShaderNodeTexWhiteNoise")
    cellid.location = (-700, -350)
    cellid.noise_dimensions = "3D"
    nt.links.new(dots.outputs["Position"], cellid.inputs["Vector"])
    teal = nt.nodes.new("ShaderNodeMix")
    teal.data_type = "RGBA"
    teal.location = (-250, -100)
    teal.inputs[6].default_value = (0.05, 0.30, 0.34, 1)      # teal dot
    teal.inputs[7].default_value = (0.55, 0.50, 0.10, 1)      # yellow dot
    nt.links.new(cellid.outputs["Value"], teal.inputs["Factor"])
    dotmix = nt.nodes.new("ShaderNodeMix")
    dotmix.data_type = "RGBA"
    dotmix.location = (-60, 60)
    nt.links.new(dot_r.outputs["Color"], dotmix.inputs["Factor"])
    nt.links.new(base.outputs[2], dotmix.inputs[6])
    nt.links.new(teal.outputs[2], dotmix.inputs[7])
    nt.links.new(dotmix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.92
    # fabric bump (weave)
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (100, -250)
    bump.inputs["Strength"].default_value = 0.12
    nt.links.new(weave.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_chartreuse_mat():
    """Grab poles: yellow painted metal PBR (scuffed, not flat plastic)."""
    return make_image_mat("MetroPole",
                          _tex("pbr2k/Pole/color.jpg"),
                          _tex("pbr2k/Pole/rough.jpg"),
                          _tex("pbr2k/Pole/normal.jpg"),
                          rough=0.38, metallic=0.25)


def _make_chartreuse_mat_procedural():
    m, nt, b = _new_mat("MetroPole")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-700, 0)
    wear = _noise(nt, 8.0, 6, (-500, 0))
    nt.links.new(tc.outputs["Object"], wear.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-250, 0)
    mix.inputs["Factor"].default_value = 0.3
    nt.links.new(wear.outputs["Fac"], mix.inputs["Factor"])
    mix.inputs[6].default_value = (0.60, 0.53, 0.05, 1)       # safety yellow
    mix.inputs[7].default_value = (0.25, 0.22, 0.04, 1)       # worn/dirty
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.35
    return m


def make_handle_mat():
    m, nt, b = _new_mat("MetroHandle")
    b.inputs["Base Color"].default_value = (0.70, 0.60, 0.05, 1)  # yellow strap
    b.inputs["Roughness"].default_value = 0.45
    return m


def make_chrome_mat():
    m, nt, b = _new_mat("MetroChrome")
    b.inputs["Base Color"].default_value = (0.62, 0.63, 0.65, 1)
    b.inputs["Metallic"].default_value = 1.0
    b.inputs["Roughness"].default_value = 0.18
    return m


def make_car_floor_mat():
    """Worn carriage floor: grey vinyl with dirt ground into it and darker
    walk-worn paths. The old version read clean; this has taken a lot of feet
    (user: 'too grey/silver, get colourful textures')."""
    m, nt, b = _new_mat("MetroCarFloor")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1000, 0)
    # base vinyl, slowly varying so it is not a flat slab
    vary = _noise(nt, 1.8, 5, (-750, 280))
    nt.links.new(tc.outputs["Object"], vary.inputs["Vector"])
    base = nt.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    base.location = (-500, 280)
    nt.links.new(vary.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.16, 0.15, 0.14, 1)     # warm grey vinyl
    base.inputs[7].default_value = (0.105, 0.098, 0.088, 1)  # worn variant
    # ground-in dirt / scuffs (medium scale, high detail)
    scuff = _noise(nt, 3.0, 9, (-750, 20))
    nt.links.new(tc.outputs["Object"], scuff.inputs["Vector"])
    scuff_r = _ramp(nt, 0.40, 0.72, (-550, 20))
    nt.links.new(scuff.outputs["Fac"], scuff_r.inputs["Fac"])
    mixd = nt.nodes.new("ShaderNodeMix")
    mixd.data_type = "RGBA"
    mixd.location = (-280, 180)
    nt.links.new(scuff_r.outputs["Color"], mixd.inputs["Factor"])
    nt.links.new(base.outputs[2], mixd.inputs[6])
    mixd.inputs[7].default_value = (0.05, 0.045, 0.04, 1)    # ground-in dirt
    nt.links.new(mixd.outputs[2], b.inputs["Base Color"])
    # roughness: scuffed/dirty is rougher than the clean sheen
    rgh = nt.nodes.new("ShaderNodeMapRange")
    rgh.location = (-280, -120)
    rgh.inputs["To Min"].default_value = 0.38
    rgh.inputs["To Max"].default_value = 0.82
    nt.links.new(scuff.outputs["Fac"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], b.inputs["Roughness"])
    fine = _noise(nt, 45.0, 4, (-280, -360))
    nt.links.new(tc.outputs["Object"], fine.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (-60, -320)
    bump.inputs["Strength"].default_value = 0.06
    nt.links.new(fine.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_car_wall_mat():
    """Dingy, heavily-used carriage wall panelling. The old version was a flat
    clean light-grey -- user: 'too grey/silver, get colourful textures'. This
    grades a grey-green base with slow colour variation, runs rust-brown water
    streaks down the panels, settles patchy grime and rust stains, and roughens
    where it is dirty -- a train that has run for years, not a new one."""
    m, nt, b = _new_mat("MetroCarWall")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1500, 0)
    # base: grey-green panel, slowly varying so panels are not uniform
    vary = _noise(nt, 1.5, 5, (-1250, 320))
    nt.links.new(tc.outputs["Object"], vary.inputs["Vector"])
    base = nt.nodes.new("ShaderNodeMix")
    base.data_type = "RGBA"
    base.location = (-1000, 320)
    nt.links.new(vary.outputs["Fac"], base.inputs["Factor"])
    base.inputs[6].default_value = (0.44, 0.45, 0.39, 1)     # grey-green
    base.inputs[7].default_value = (0.32, 0.32, 0.26, 1)     # dingy olive
    # vertical water/rust streaks: noise squashed along Z runs down the panel
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.location = (-1250, 60)
    mp.inputs["Scale"].default_value = (3.0, 3.0, 0.20)
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    streak = _noise(nt, 4.0, 6, (-1050, 60))
    nt.links.new(mp.outputs["Vector"], streak.inputs["Vector"])
    streak_r = _ramp(nt, 0.46, 0.74, (-850, 60))
    nt.links.new(streak.outputs["Fac"], streak_r.inputs["Fac"])
    streak_amt = nt.nodes.new("ShaderNodeMath")
    streak_amt.operation = "MULTIPLY"
    streak_amt.location = (-650, 60)
    streak_amt.inputs[1].default_value = 0.4
    nt.links.new(streak_r.outputs["Color"], streak_amt.inputs[0])
    # patchy grime
    grime = _noise(nt, 4.0, 8, (-1250, -220))
    nt.links.new(tc.outputs["Object"], grime.inputs["Vector"])
    grime_r = _ramp(nt, 0.50, 0.80, (-1050, -220))
    nt.links.new(grime.outputs["Fac"], grime_r.inputs["Fac"])
    # rust-brown stains (broader, warmer)
    rust = _noise(nt, 2.0, 6, (-1250, -500))
    nt.links.new(tc.outputs["Object"], rust.inputs["Vector"])
    rust_r = _ramp(nt, 0.60, 0.88, (-1050, -500))
    nt.links.new(rust.outputs["Fac"], rust_r.inputs["Fac"])
    rust_amt = nt.nodes.new("ShaderNodeMath")
    rust_amt.operation = "MULTIPLY"
    rust_amt.location = (-850, -500)
    rust_amt.inputs[1].default_value = 0.55
    nt.links.new(rust_r.outputs["Color"], rust_amt.inputs[0])
    # grime pass: darken base toward dirt brown
    mixg = nt.nodes.new("ShaderNodeMix")
    mixg.data_type = "RGBA"
    mixg.location = (-600, -100)
    nt.links.new(grime_r.outputs["Color"], mixg.inputs["Factor"])
    nt.links.new(base.outputs[2], mixg.inputs[6])
    mixg.inputs[7].default_value = (0.10, 0.085, 0.06, 1)    # deep dirt
    # rust pass
    mixr = nt.nodes.new("ShaderNodeMix")
    mixr.data_type = "RGBA"
    mixr.location = (-380, -100)
    nt.links.new(rust_amt.outputs["Value"], mixr.inputs["Factor"])
    nt.links.new(mixg.outputs[2], mixr.inputs[6])
    mixr.inputs[7].default_value = (0.22, 0.11, 0.045, 1)    # rust brown
    # streak pass
    mixes = nt.nodes.new("ShaderNodeMix")
    mixes.data_type = "RGBA"
    mixes.location = (-160, 0)
    nt.links.new(streak_amt.outputs["Value"], mixes.inputs["Factor"])
    nt.links.new(mixr.outputs[2], mixes.inputs[6])
    mixes.inputs[7].default_value = (0.16, 0.12, 0.08, 1)    # streak tone
    nt.links.new(mixes.outputs[2], b.inputs["Base Color"])
    # roughness: dirty/streaked is rougher than the panel
    rgh = nt.nodes.new("ShaderNodeMapRange")
    rgh.location = (-160, -280)
    rgh.inputs["To Min"].default_value = 0.42
    rgh.inputs["To Max"].default_value = 0.88
    nt.links.new(grime.outputs["Fac"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], b.inputs["Roughness"])
    # subtle grime bump
    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (60, -420)
    bump.inputs["Strength"].default_value = 0.08
    nt.links.new(grime.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], b.inputs["Normal"])
    return m


def make_window_glass_mat(name="MetroWinGlass"):
    """Transmissive night glass: real transmission so the lit interior reads
    from outside (and the dark platform from inside), with faint grime
    drifting the roughness so reflections break up."""
    m, nt, b = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, -200)
    grime = _noise(nt, 9.0, 5, (-600, -200))
    nt.links.new(tc.outputs["Object"], grime.inputs["Vector"])
    rgh = nt.nodes.new("ShaderNodeMapRange")
    rgh.location = (-350, -200)
    rgh.inputs["From Min"].default_value = 0.35
    rgh.inputs["From Max"].default_value = 0.65
    rgh.inputs["To Min"].default_value = 0.02
    rgh.inputs["To Max"].default_value = 0.09
    nt.links.new(grime.outputs["Fac"], rgh.inputs["Value"])
    nt.links.new(rgh.outputs["Result"], b.inputs["Roughness"])
    b.inputs["Base Color"].default_value = (0.72, 0.82, 0.78, 1)
    b.inputs["Metallic"].default_value = 0.0
    b.inputs["IOR"].default_value = 1.45
    b.inputs["Transmission Weight"].default_value = 1.0
    return m


def make_led_board_mat():
    """Amber LED dot-matrix departure board (emissive, flicker-animated)."""
    m = bpy.data.materials.get("MetroLEDBoard")
    if m is not None:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new("MetroLEDBoard")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.location = (200, 0)
    em.inputs["Color"].default_value = (1.0, 0.55, 0.10, 1)   # amber
    em.inputs["Strength"].default_value = 6.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m, em


def make_emission_mat(name, color, strength):
    m = bpy.data.materials.get(name)
    if m is not None:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return m


# ------------------------------------------------------- image-texture mats --
# Real PBR scans (ambientCG, CC0) + generated ad posters. These carry image
# textures so they export straight to glTF (no bake pass) and never alias like
# the old procedural brick/puddle floor did (the platform "black bands").
_HERE = os.path.dirname(os.path.abspath(__file__))
_TEX_DIR = os.path.join(_HERE, "tex")
_ADS_DIR = os.path.join(_TEX_DIR, "ads")


def _tex(name):
    return os.path.join(_TEX_DIR, *name.split("/"))


def make_image_mat(name, img_path, rough_path=None, normal_path=None,
                   rough=0.85, metallic=0.0):
    """Principled material driven by image textures on UV coordinates."""
    m, nt, b = _new_mat(name)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-800, 0)
    img = nt.nodes.new("ShaderNodeTexImage")
    img.location = (-500, 120)
    img.image = bpy.data.images.load(img_path, check_existing=True)
    nt.links.new(tc.outputs["UV"], img.inputs["Vector"])
    nt.links.new(img.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metallic
    if rough_path:
        rimg = nt.nodes.new("ShaderNodeTexImage")
        rimg.location = (-500, -160)
        rimg.image = bpy.data.images.load(rough_path, check_existing=True)
        rimg.image.colorspace_settings.name = "Non-Color"
        nt.links.new(tc.outputs["UV"], rimg.inputs["Vector"])
        nt.links.new(rimg.outputs["Color"], b.inputs["Roughness"])
    if normal_path:
        nimg = nt.nodes.new("ShaderNodeTexImage")
        nimg.location = (-500, -440)
        nimg.image = bpy.data.images.load(normal_path, check_existing=True)
        nimg.image.colorspace_settings.name = "Non-Color"
        nt.links.new(tc.outputs["UV"], nimg.inputs["Vector"])
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-200, -440)
        nt.links.new(nimg.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], b.inputs["Normal"])
    return m


def uv_cube_project(objs, tile):
    """Box-project UVs at WORLD scale so a tiled PBR scan keeps real-world size
    (1 UV unit = `tile` metres).

    WHY THIS IS HAND-WRITTEN AND NOT bpy.ops.uv.cube_project:
    _box() leaves the mesh as a UNIT CUBE -- local vertices span -1..1 on every
    axis -- and puts the physical size on obj.scale. Verified on the built
    blend: Platform has scale (2.5, 64, 0.6) over local verts -1..1, i.e. it is
    5 x 128 x 1.2 m in the world. The cube_project OPERATOR projects in LOCAL
    space and ignores obj.scale, so it maps that entire 128 m slab to a single
    0-1 stretch -- one 2k scan smeared over the whole platform. Same for every
    other _box() object: the train body, the trough walls, the ceiling, the
    seats. (Tunnel walls looked fine only because their scale is 1.)

    So UVs are computed here as local * scale, which is the world-space size.
    Each face is projected on the two axes perpendicular to its normal, so a
    face keeps its true world proportions and the scan tiles at `tile` metres
    per repeat no matter how big the object is."""
    done = 0
    for o in objs:
        if o.type != "MESH" or not o.data.vertices:
            continue
        me = o.data
        if not me.uv_layers:
            me.uv_layers.new(name="UVMap")
        uv = me.uv_layers.active
        sx, sy, sz = o.scale
        sc = (sx, sy, sz)
        for poly in me.polygons:
            nx, ny, nz = abs(poly.normal.x), abs(poly.normal.y), abs(poly.normal.z)
            if nz >= nx and nz >= ny:        # face normal is +/-Z
                i, j = 0, 1
            elif nx >= ny:                   # face normal is +/-X
                i, j = 1, 2
            else:                            # face normal is +/-Y
                i, j = 0, 2
            si, sj = sc[i], sc[j]
            for li in poly.loop_indices:
                co = me.vertices[me.loops[li].vertex_index].co
                uv.data[li].uv = (co[i] * si / tile, co[j] * sj / tile)
        me.update()
        done += 1
    if done:
        print("  uv_cube_project: %d objects @ %.2f m/tile" % (done, tile))
    return done


def uv_project_by_mat(mat_names, tile):
    obs = [o for o in bpy.data.objects
           if o.type == "MESH" and o.data.materials
           and o.data.materials[0] is not None
           and o.data.materials[0].name in mat_names]
    uv_cube_project(obs, tile)


def uv_ad_panels():
    """Give the ad panels explicit, upright, aspect-correct UVs.

    The panels used default cube UVs plus a blind V-flip, so their orientation
    was never actually verified -- and flipping V on every loop of a box flips
    all six faces at once, which is not the same as turning the poster upright.

    Here the visible face is written directly: the panel's local verts span
    -1..1 (_box keeps a unit cube and scales the object), so on the +/-X faces
    U runs along Y and V runs along Z, both mapped 0..1. V increases with +Z,
    which is UP in the world, so the 640x144 poster lands upright by
    construction instead of by guesswork. The panel is 0.80 x 0.18 m = 4.44:1
    and the image is 640x144 = 4.44:1, so there is no aspect stretch either.
    Side faces get a corner UV so their edges cannot smear the artwork."""
    n = 0
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        if not o.name.startswith("AdPanel"):
            continue
        me = o.data
        uv = me.uv_layers.active
        for poly in me.polygons:
            nx = abs(poly.normal.x)
            ny = abs(poly.normal.y)
            nz = abs(poly.normal.z)
            if nx >= ny and nx >= nz:
                for li in poly.loop_indices:
                    co = me.vertices[me.loops[li].vertex_index].co
                    uv.data[li].uv = ((co.y + 1.0) * 0.5, (co.z + 1.0) * 0.5)
            else:
                for li in poly.loop_indices:
                    uv.data[li].uv = (0.0, 0.0)
        me.update()
        n += 1
    print("  uv_ad_panels: %d panels (upright, aspect-correct)" % n)
    return n


def flip_uv_v(mat_names):
    """Flip the V axis of every UV loop on objects using these materials.

    Fixes image textures that come out upside down (the ad posters and the
    platform posters). Done on the MESH UVs rather than with a Mapping node
    because a Mapping node does not reliably survive the glTF export, whereas
    baked-in UVs always do."""
    n = 0
    for o in bpy.data.objects:
        if o.type != "MESH" or not o.data.uv_layers:
            continue
        if not (o.data.materials and o.data.materials[0] is not None
                and o.data.materials[0].name in mat_names):
            continue
        for uv in o.data.uv_layers:
            for d in uv.data:
                d.uv[1] = 1.0 - d.uv[1]
        n += 1
    print("  flip_uv_v: %d objects" % n)


def _bevel(ob, width=0.02, segs=2):
    """Soften a box's hard 90-degree edges (user 2026-12-19: "the opening in
    between the carriages has sharp edges"). export_apply=True on the glTF
    exporter applies this modifier, so the rounding reaches Godot."""
    if ob is None:
        return ob
    m = ob.modifiers.new("bev", "BEVEL")
    m.width = width
    m.segments = segs
    m.limit_method = "ANGLE"
    m.angle_limit = math.radians(40)
    return ob


_AD_MATS = None
_POSTER_MATS = None


def _ad_mats():
    global _AD_MATS
    if _AD_MATS is None:
        _AD_MATS = [make_image_mat("AdPanel%d" % i,
                                   _ADS_DIR + "\\ad_%d.jpg" % i, rough=0.5)
                    for i in range(6)]
    return _AD_MATS


def _poster_mats():
    global _POSTER_MATS
    if _POSTER_MATS is None:
        _POSTER_MATS = [make_image_mat("MetroPoster%d" % i,
                                       _ADS_DIR + "\\poster_%d.jpg" % i,
                                       rough=0.8) for i in range(2)]
    return _POSTER_MATS


def _build_ad_strip(tag, seg, ya, yb, wall_x, sgn, parent, skip_ys=None):
    """Ad panel run above the window band: 0.80 x 0.18 m vintage posters cycled
    through the generated set, 6 cm dark gaps, protruding 8 mm off the interior
    wall face. Default cube UVs stretch each poster onto its panel.

    skip_ys: door centres to leave clear (user 2026-12-19: "remove the
    advertisement from where doors are supposed to be"). The far-wall run spans
    the whole car and was laying posters straight across every far-side doorway.
    A poster is 0.80 m wide (0.40 half) and a doorway 1.50 m (0.75 half), so any
    centre within 1.15 m of a door is dropped."""
    mats = _ad_mats()
    if not mats:
        return
    span = yb - ya
    n = max(int(span // 0.86), 1)
    pad = (span - (n * 0.80 + (n - 1) * 0.06)) / 2
    x = wall_x + sgn * 0.008
    dropped = 0
    for k in range(n):
        yc = ya + pad + 0.40 + k * 0.86
        if skip_ys and any(abs(yc - d) < 1.15 for d in skip_ys):
            dropped += 1
            continue
        parent(_box("AdPanel%s%d_%d" % (tag, seg, k), (x, yc, 2.065),
                    (0.012, 0.80, 0.18), mats[k % len(mats)]))
    if dropped:
        print("    ad strip %s%d: %d panel(s) dropped over doorways"
              % (tag, seg, dropped))


def make_silhouette_mat():
    """The wraith: near-black, export-safe.

    This is the single most important material in the shot and it was rendering
    as a LIGHT GREY BLOB, because the Mix-node noise below does not survive
    glTF export and the socket default (0.8) won. A flat near-black constant
    exports exactly as written -- the figure is a silhouette, it gains nothing
    from surface texture, and it cannot be lost to the exporter this way."""
    m = make_simple_mat("MetroSilhouette", (0.012, 0.012, 0.014), rough=0.85)
    return m


def _make_silhouette_mat_procedural():
    m, nt, b = _new_mat("MetroSilhouette")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-700, 0)
    n = _noise(nt, 6.0, 6, (-500, 0))
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.location = (-250, 0)
    mix.inputs["Factor"].default_value = 0.4
    nt.links.new(n.outputs["Fac"], mix.inputs["Factor"])
    mix.inputs[6].default_value = (0.012, 0.012, 0.014, 1)
    mix.inputs[7].default_value = (0.03, 0.03, 0.033, 1)
    nt.links.new(mix.outputs[2], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.85
    return m


# ---------------------------------------------------------- world / fog -----
def _build_world():
    world = bpy.context.scene.world or bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Color"].default_value = (0.001, 0.0015, 0.0015, 1)
    bg.inputs["Strength"].default_value = 1.0
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])
    vol = nt.nodes.new("ShaderNodeVolumeScatter")
    vol.inputs["Color"].default_value = (0.70, 0.80, 0.78, 1)
    vol.inputs["Density"].default_value = 0.010
    vol.inputs["Anisotropy"].default_value = 0.4
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])


# ------------------------------------------------------------- silhouette ---
def build_silhouette(name, loc, mat, height=1.80, face=1):
    """Creepy hooded wraith, rebuilt to match the user's reference image:
    voluminous floor-length CLOAK with deep vertical folds (bmesh surface of
    revolution, fold perturbation strongest at the hem), soft cowl hood with a
    slight forward peak, small chest CLASP where the fabric gathers, draped
    waist SASH, and two small intense orange eyes recessed in a black void.
    No shoulder-cape sphere -- that was the 'bust bump' the user rejected.
    Every part is named name+"_*" so the prefix-based hide_render keyframes
    in _anim_silhouettes cover the whole figure. `face`: +1 faces +Y, -1
    faces -Y. Stands perfectly still -- stillness reads as wrongness."""
    s = height / 1.80
    L = (loc[0], loc[1], loc[2])

    # --- cloak: surface of revolution with vertical fold perturbation -------
    mesh = bpy.data.meshes.new(name + "_cloak")
    bm = bmesh.new()
    rings, segs = 14, 48
    hem_r, top_r, top_z = 0.52 * s, 0.17 * s, 1.46 * s
    prev = None
    for i in range(rings + 1):
        t = i / rings                              # 0 = hem, 1 = shoulders
        z = t * top_z
        r0 = hem_r + (top_r - hem_r) * (t ** 0.85)
        ring = []
        for j in range(segs):
            th = 2 * math.pi * j / segs
            fold = (0.085 * math.sin(9 * th + 0.7)
                    + 0.045 * math.sin(17 * th + 2.1)
                    + 0.026 * math.sin(29 * th))
            fold *= (1.0 - 0.75 * t)               # folds settle at shoulders
            r = r0 * (1.0 + fold)
            ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
        if prev is not None:
            for j in range(segs):
                bm.faces.new((prev[j], prev[(j + 1) % segs],
                              ring[(j + 1) % segs], ring[j]))
        prev = ring
    bm.faces.new(reversed(prev))                   # cap the shoulders
    bm.to_mesh(mesh)
    bm.free()
    cloak = bpy.data.objects.new(name + "_cloak", mesh)
    cloak.location = L
    bpy.context.scene.collection.objects.link(cloak)
    cloak.data.materials.append(mat)
    for p in mesh.polygons:
        p.use_smooth = True

    # cowl hood: a TALL soft egg leaning slightly forward -- a soft cowl,
    # no spike. (The old build stacked a cone on a sphere: "pointy and round
    # head", user 2026-12-18.) The tilt suggests the reference's forward peak.
    _sphere(name + "_hood", (L[0], L[1] + face * 0.02 * s, L[2] + 1.58 * s),
            0.185 * s, mat, scale=(0.82, 0.92, 1.38))
    bpy.data.objects[name + "_hood"].rotation_euler = (
        math.radians(-8 * face), 0.0, 0.0)

    # chest clasp where the cloak fabric gathers (reference detail)
    _sphere(name + "_clasp", (L[0], L[1] + face * 0.165 * s, L[2] + 1.32 * s),
            0.022 * s, mat)
    # draped waist sash
    bpy.ops.mesh.primitive_torus_add(
        location=(L[0], L[1], L[2] + 0.95 * s),
        major_radius=0.30 * s, minor_radius=0.030 * s)
    sash = bpy.context.active_object
    sash.name = name + "_sash"
    sash.scale = (1.0, 0.75, 0.55)
    sash.data.materials.append(mat)
    bpy.ops.object.shade_smooth()

    # the void: black face cavity PROUD of the hood surface. It used to sit
    # INSIDE the hood sphere (hood front at eye height is ~0.19-0.21 out from
    # L) -- the f1550 spot-check showed one orange blob: the spill light
    # pooling on the cowl with both eyes hidden behind it.
    void_m = make_simple_mat("HoodVoid", (0.001, 0.001, 0.001), 1.0, 0.0)
    _sphere(name + "_void", (L[0], L[1] + face * 0.17 * s, L[2] + 1.565 * s),
            0.115 * s, void_m, scale=(0.85, 0.55, 1.0))
    # two orange eyes sized and spaced to read as TWO distinct dots from
    # ~75 m down the train (viewer boards the tail car, walks to the cab car,
    # then turns and looks back): 0.076 m spheres, 0.15 m apart, emission 250
    eye_m = make_emission_mat("EyeGlow", (1.0, 0.28, 0.02), 250.0)
    for i, ex in enumerate((-0.075, 0.075)):
        _sphere(name + "_eye%d" % i,
                (L[0] + ex * s, L[1] + face * 0.23 * s, L[2] + 1.60 * s),
                0.038 * s, eye_m)
    # orange halo light: through the scene fog it marks the wraith's head at
    # distance even when the eyes alone are about a pixel
    _point_light(name + "_eyeL", (L[0], L[1] + face * 0.55 * s, L[2] + 1.62 * s),
                 40.0, (1.0, 0.32, 0.05), 0.05)


# --------------------------------------------------------------- build ------
def _spot_light(name, loc, energy, color, spot_size=35, blend=0.3,
                radius=0.05, rot=(0, 0, 0)):
    ld = bpy.data.lights.new(name, "SPOT")
    ld.energy = energy
    ld.color = color
    ld.spot_size = math.radians(spot_size)
    ld.spot_blend = blend
    ld.shadow_soft_size = radius
    o = bpy.data.objects.new(name, ld)
    o.location = loc
    o.rotation_euler = Euler(rot)
    bpy.context.collection.objects.link(o)
    return o


def _build_tunnels():
    """Black tunnel mouths beyond both platform ends. Sparse amber wall
    markers give the arriving train something to emerge from and the
    departure real parallax in the dark."""
    m_blk = make_simple_mat("TunnelBlack", (0.004, 0.004, 0.005), 0.95)
    m_mark = make_emission_mat("TunnelMark", (1.0, 0.45, 0.12), 1.6)
    for sgn in (-1, 1):
        _box("TunnelBox%d" % (sgn + 1), (-2.1, sgn * (PLAT_Y1 + 7.0), 1.2),
             (5.0, 14.0, 5.2), m_blk)
        for k in range(1, 6):
            _cyl("TunnelMark%d_%d" % (sgn + 1, k),
                 (-4.14, sgn * (PLAT_Y1 + k * 2.4), 1.1),
                 0.035, 0.02, m_mark, rot=(0, math.radians(90), 0), verts=8)


def _build_platform_dressing():
    """Creative set-dressing pass (23-item realism list). Every prop earns
    its place: decay, abandoned-hurry storytelling, and services a real
    station would have."""
    m_metal = bpy.data.materials["MetroMetal"]
    m_conc = bpy.data.materials["MetroConcrete"]
    m_dark = make_simple_mat("DressingDark", (0.03, 0.03, 0.032), 0.5, 0.6)
    m_steel = make_simple_mat("DressingSteel", (0.20, 0.21, 0.22), 0.35, 0.9)
    m_wood = make_image_mat("MetroBenchWood", _tex("Wood032_1K-JPG_Color.jpg"),
                            _tex("Wood032_1K-JPG_Roughness.jpg"),
                            _tex("Wood032_1K-JPG_NormalGL.jpg"), rough=0.6)
    # --- benches (one broken slat) against the back wall
    for by in (-15.0, 12.0):
        for lz in (-0.75, 0.75):
            _box("BenchLeg", (4.35, by + lz, 0.22), (0.5, 0.08, 0.44), m_conc)
        slat = 0
        for sy in (-0.9, -0.45, 0.0, 0.45, 0.9):
            if by == -15.0 and slat == 2:      # broken slat, tilted
                _box("BenchSlatBroken", (4.35, by + sy, 0.42),
                     (0.52, 0.40, 0.05), m_wood,
                     rot=(0, math.radians(14), math.radians(6)))
            else:
                _box("BenchSlat", (4.35, by + sy, 0.46), (0.52, 0.40, 0.05),
                     m_wood)
            slat += 1
    # --- CCTV on pillars: bracket, body, lens, blinking red LED
    m_led_red = make_emission_mat("CctvLed", (1.0, 0.05, 0.03), 6.0)
    for cy in (-30.0, 6.0):
        _box("CctvArm", (2.05, cy, 2.85), (0.30, 0.05, 0.05), m_steel)
        _box("CctvBody", (1.88, cy, 2.78), (0.26, 0.10, 0.10), m_dark,
             rot=(0, math.radians(18), math.radians(-12)))
        _cyl("CctvLens", (1.74, cy - 0.03, 2.74), 0.035, 0.05, m_steel,
             rot=(0, math.radians(70), math.radians(-12)), verts=10)
        _sphere("CctvLed", (1.90, cy + 0.06, 2.84), 0.012, m_led_red)
    # --- SOS intercom on a pillar, amber light
    _box("SosBox", (2.06, -18.0, 1.30), (0.10, 0.22, 0.34), m_steel)
    _sphere("SosLed", (2.00, -18.0, 1.42), 0.014,
            make_emission_mat("SosLed", (1.0, 0.55, 0.05), 4.0))
    # --- EXIT sign + stairwell spill at the far (north) end
    m_exit = make_emission_mat("ExitGlow", (0.15, 1.0, 0.35), 7.0)
    _box("ExitSign", (4.94, 58.0, 2.72), (0.03, 0.55, 0.20), m_exit)
    _text("ExitText", "EXIT", (4.92, 58.0, 2.72), 0.13,
          make_simple_mat("ExitTextM", (0.9, 0.9, 0.9), 0.4),
          rot=(math.radians(90), 0, math.radians(-90)))
    _area_light("ExitSpill", (4.4, 58.0, 2.9), 60, (0.5, 1.0, 0.7),
                size=0.6, size_y=0.3, rot=(0, math.radians(-35), 0))
    # --- glitching red countdown clock on the back wall
    _box("ClockHousing", (4.94, -20.0, 2.62), (0.06, 0.62, 0.24), m_dark)
    mat_clk = make_emission_mat("ClockGlow", (1.0, 0.08, 0.03), 9.0)
    _text("ClockText", "23:47", (4.90, -20.0, 2.62), 0.15, mat_clk,
          rot=(math.radians(90), 0, math.radians(-90)))
    # --- knocked-over wet-floor A-frame sign
    m_yell = make_simple_mat("WetSign", (0.55, 0.42, 0.03), 0.5)
    _box("WetSignF", (3.2, -24.0, 0.38), (0.02, 0.34, 0.76), m_yell,
         rot=(0, math.radians(-12), math.radians(8)))
    _box("WetSignB", (3.32, -24.0, 0.38), (0.02, 0.34, 0.76), m_yell,
         rot=(0, math.radians(14), math.radians(8)))
    # --- a single suitcase by the pillar: someone left in a hurry
    _box("Suitcase", (1.95, -6.55, 0.30), (0.20, 0.45, 0.60),
         make_simple_mat("CaseMat", (0.10, 0.06, 0.04), 0.6),
         rot=(0, 0, math.radians(4)))
    _box("SuitcaseHandle", (1.95, -6.55, 0.63), (0.03, 0.16, 0.06), m_dark)
    # --- torn poster frames + blackened route map on the back wall
    for pi, (py_, torn) in enumerate(((-2.0, True), (20.0, False), (34.0, True))):
        _box("PosterFrame", (4.95, py_, 1.75), (0.04, 0.95, 1.30), m_wood)
        _pm = _poster_mats()
        _box("PosterPaper", (4.92, py_, 1.75), (0.01, 0.85, 1.20),
             _pm[pi % len(_pm)] if _pm else
             make_simple_mat("PosterPap%d" % int(abs(py_) * 10),
                             (0.30, 0.28, 0.24), 0.8))
        if torn:
            _box("PosterTear", (4.91, py_ + 0.2, 1.35), (0.008, 0.5, 0.5),
                 make_simple_mat("TearMat%d" % int(abs(py_) * 10),
                                 (0.05, 0.05, 0.05), 0.9),
                 rot=(math.radians(9), 0, 0))
    # --- conduit + cable tray runs along the back wall (full length)
    for cz, cr in ((2.95, 0.035), (2.86, 0.028), (2.99, 0.022)):
        _cyl("Conduit", (4.88, 0, cz), cr, PLAT_Y1 - PLAT_Y0, m_steel,
             rot=(math.radians(90), 0, 0), verts=8)
    _box("CableTray", (4.90, 0, 2.74), (0.16, PLAT_Y1 - PLAT_Y0, 0.05), m_dark)
    # --- MIND THE GAP stencils along the platform edge
    m_sten = make_simple_mat("StencilMat", (0.55, 0.53, 0.48), 0.75)
    y = PLAT_Y0 + 4
    k = 0
    while y < PLAT_Y1 - 2:
        _text("StencilGap%d" % k, "MIND THE GAP", (0.62, y, 0.012), 0.11,
              m_sten, rot=(0, 0, math.radians(90)))
        y += 16
        k += 1
    # --- water drips + missing tiles on the back wall
    m_drip = make_simple_mat("DripMat", (0.02, 0.025, 0.02), 0.3)
    for dy_ in (-10.0, 16.0, 40.0, -34.0):
        _box("DripStain", (4.96, dy_, 2.2), (0.01, 0.10, 1.9), m_drip)
        _cyl("DripPool", (4.7, dy_, 0.004), 0.30, 0.005, m_drip, verts=14)
    for tz in (-8.0, 7.5, 27.0, -41.0):
        _box("MissingTile", (4.96, tz, 1.1), (0.02, 0.16, 0.16),
             make_simple_mat("TileHole%d" % int(abs(tz) * 10),
                             (0.015, 0.015, 0.014), 0.9))
    # --- dropped work glove + spilled coffee cup near the tactile strip
    _sphere("Glove", (0.85, -31.0, 0.03), 0.07,
            make_simple_mat("GloveMat", (0.10, 0.08, 0.05), 0.8),
            scale=(1.0, 1.4, 0.4))
    _cyl("CoffeeCup", (1.1, -30.4, 0.045), 0.04, 0.09,
         make_simple_mat("CupMat", (0.45, 0.42, 0.38), 0.6),
         rot=(math.radians(90), 0, math.radians(30)), verts=10)
    _cyl("CoffeeSpill", (1.22, -30.55, 0.004), 0.09, 0.004,
         make_simple_mat("CoffeeMat", (0.05, 0.03, 0.015), 0.15), verts=12)
    # --- ceiling vent with a light shaft (volumetrics pick it up)
    _box("CeilVent", (1.4, -24.0, 3.19), (0.5, 0.5, 0.03), m_dark)
    _spot_light("VentShaft", (1.4, -24.0, 3.15), 250, (0.75, 0.85, 1.0),
                spot_size=18, rot=(0, 0, 0))


def build_platform():
    # Real PBR scans (ambientCG CC0) replace the procedural surfaces that
    # aliased into "black bands" when baked (floor brick mortar + puddle noise)
    # and read as cardboard (pillars). Image-textured -> glTF direct, no bake.
    make_concrete_mat()  # registers MetroConcrete (bench legs fetch by name)
    # floor / wall / ceiling are DIFFERENT materials at different values
    # (user: "floor walls and ceilings of the platform cannot be using the same
    # texture"). Upgraded 2026-12-19 from the old 1K ambientCG scans -- those
    # read soft and low-res next to the 2k drop ("columns look like cardboard")
    # -- to full 2k PBR sets with their own colour/roughness/normal.
    m_floor = make_image_mat("MetroFloorReal",
                             _tex("pbr2k/PlatFloor/color.jpg"),
                             _tex("pbr2k/PlatFloor/rough.jpg"),
                             _tex("pbr2k/PlatFloor/normal.jpg"), rough=0.78)
    # trough wall: white subway tile, the canonical tube-station wall face
    m_wall = make_image_mat("MetroWallTrough",
                            _tex("pbr2k/PlatWall/color.jpg"),
                            _tex("pbr2k/PlatWall/rough.jpg"),
                            _tex("pbr2k/PlatWall/normal.jpg"), rough=0.28)
    # Platform WALL -> glazed white subway tile (user 2026-12-19: "platform
    # ceiling and wall has same texture, i'd like a different texture for the
    # wall"). It was dirty concrete, the same material family as the concrete
    # ceiling, so under the dim fluorescents the two read as one surface.
    # Glazed tile is the canonical tube-station wall AND the strongest possible
    # break: at rough=0.22 it takes a specular streak from the Fluoro tubes
    # while the matte ceiling stays flat, so they separate even in the dark.
    m_wall_back = make_image_mat("MetroWallTiledReal",
                                 _tex("pbr2k/PlatWall/color.jpg"),
                                 _tex("pbr2k/PlatWall/rough.jpg"),
                                 _tex("pbr2k/PlatWall/normal.jpg"), rough=0.22)
    # COLUMNS -> brushed steel (user: "and columns as well"). Scratched
    # light-grey concrete was the third surface in the same concrete family as
    # the ceiling and the old back wall. Steel-clad columns are plausible on
    # tube stock and read unmistakably differently: metallic, directional
    # scratch highlights, and a roughness that catches the light the tile and
    # concrete both drop.
    m_pillar = make_image_mat("MetroPillarSteel",
                              _tex("pbr2k/TrainSteel/color.jpg"),
                              _tex("pbr2k/TrainSteel/rough.jpg"),
                              _tex("pbr2k/TrainSteel/normal.jpg"), rough=0.35)
    m_yellow = make_tactile_mat()
    m_rail = make_rail_mat()
    m_rail_head = make_rail_head_mat()
    m_sleeper = make_simple_mat("MetroSleeper", (0.05, 0.035, 0.025), 0.9)
    m_ballast = make_concrete_mat("MetroBallast", base=(0.05, 0.05, 0.05))
    m_metal = make_simple_mat("MetroMetal", (0.10, 0.10, 0.11), 0.45, 0.8)
    m_ceil = make_image_mat("MetroCeilReal",
                            _tex("pbr2k/PlatCeil/color.jpg"),
                            _tex("pbr2k/PlatCeil/rough.jpg"),
                            _tex("pbr2k/PlatCeil/normal.jpg"), rough=0.85)

    # platform slab + tactile strip
    _box("Platform", ((PLAT_X0 + PLAT_X1) / 2, 0, -0.6),
         (PLAT_X1 - PLAT_X0, PLAT_Y1 - PLAT_Y0, 1.2), m_floor)
    _box("Tactile", (0.26, 0, 0.015), (0.20, PLAT_Y1 - PLAT_Y0, 0.03), m_yellow)
    # trough
    _box("TroughFloor", (-2.1, 0, -1.15), (4.2, PLAT_Y1 - PLAT_Y0, 0.1), m_ballast)
    _box("TroughWallFar", (TROUGH_X0 - 0.1, 0, 1.0), (0.25, PLAT_Y1 - PLAT_Y0, 4.4), m_wall)
    # rails + sleepers
    for rx in (-1.3, -2.7):
        _box("RailWeb", (rx, 0, -1.06), (0.06, PLAT_Y1 - PLAT_Y0, 0.10), m_rail)
        _box("RailHead", (rx, 0, -0.985), (0.075, PLAT_Y1 - PLAT_Y0, 0.05), m_rail_head)
    y = PLAT_Y0
    i = 0
    while y < PLAT_Y1:
        _box("Sleeper%d" % i, (-2.0, y, -1.08), (2.1, 0.24, 0.09), m_sleeper)
        y += 0.65
        i += 1
    # back wall + ceiling + pillars
    _box("WallBack", (PLAT_X1 + 0.1, 0, 1.6), (0.25, PLAT_Y1 - PLAT_Y0, 3.2), m_wall_back)
    _box("Ceiling", (2.2, 0, 3.33), (6.0, PLAT_Y1 - PLAT_Y0, 0.26), m_ceil)
    for py in range(-60, 61, 6):
        _box("Pillar", (2.3, py, 1.6), (0.45, 0.45, 3.2), m_pillar)
        _box("PillarKick", (2.3, py, 0.09), (0.49, 0.49, 0.18), m_metal)
    # end walls: platform side only -- the track opening stays clear so the
    # train passes through into the tunnel boxes
    for ey in (PLAT_Y0 - 0.3, PLAT_Y1 + 0.3):
        _box("EndWallPlat", (2.5, ey, 1.6), (5.0, 0.3, 3.2), m_wall)


def build_lighting_and_props():
    m_metal = bpy.data.materials["MetroMetal"]
    tube_on = make_emission_mat("TubeOn", (0.72, 0.88, 1.0), 30.0)
    tube_off = make_simple_mat("MetroTubeOff", (0.10, 0.10, 0.09), 0.3)
    fixture_states = []
    # a few dead, a couple failing, most on-but-sickly for the horror mood
    for fy in range(-60, 61, 6):
        r = random.random()
        if r < 0.30:
            kind = "off"
        elif r < 0.45:
            kind = "dying"
        else:
            kind = "on"
        fixture_states.append((fy, kind))
    for fy, kind in fixture_states:
        if fy == 6:
            kind = "on"   # this fixture gets the subtle throughout-flicker
        # x=1.4: clear of the pillar line at x=2.3 (same y grid) -- fixtures
        # at 2.2 were embedded in the pillars, trapping the area lights
        _box("Fixture", (1.4, fy, 3.10), (0.16, 1.35, 0.10), m_metal)
        if kind == "on":
            tm = tube_on
            if fy == 6:
                # dedicated emission material so this visible tube flickers in
                # sync with its FluoFlicker light (keyed in _anim_flicker)
                tm = make_emission_mat("TubeOnF", (0.72, 0.88, 1.0), 30.0)
            _cyl("Tube", (1.4, fy, 3.02), 0.030, 1.25, tm,
                 rot=(math.radians(90), 0, 0), verts=10)
            lt = _area_light("Fluo", (1.4, fy, 2.99), 400, (0.70, 0.86, 1.0),
                             size=1.2, size_y=0.28)
            if fy == 6:
                lt.name = "FluoFlicker"
                lt.data.name = "FluoFlicker"
        elif kind == "dying":
            _cyl("Tube", (1.4, fy, 3.02), 0.030, 1.25, tube_off,
                 rot=(math.radians(90), 0, 0), verts=10)
            _area_light("FluoD", (1.4, fy, 2.99), 24, (0.8, 0.85, 1.0),
                        size=1.2, size_y=0.28)
        else:
            _cyl("Tube", (1.4, fy, 3.02), 0.030, 1.25, tube_off,
                 rot=(math.radians(90), 0, 0), verts=10)
    # red emergency light at the far end (backlights silhouette #1)
    _box("EmgBox", (2.1, 29.55, 2.5), (0.25, 0.10, 0.16),
         make_emission_mat("EmgGlow", (1.0, 0.04, 0.04), 8.0))
    _point_light("EmgRed", (2.0, 29.45, 2.45), 550, (1.0, 0.08, 0.06), 0.12)
    # scattered paper + stains
    m_paper = make_simple_mat("MetroPaper", (0.42, 0.40, 0.36), 0.85)
    m_stain = make_simple_mat("MetroStain", (0.02, 0.02, 0.018), 0.55)
    for i in range(60):
        px = random.uniform(0.7, 4.2)
        py = random.uniform(-60, 60)
        sz = random.uniform(0.12, 0.22)
        _box("Paper%d" % i, (px, py, 0.003 + random.uniform(0, 0.003)),
             (sz, sz * random.uniform(0.6, 0.85), 0.004), m_paper,
             rot=(0, 0, random.uniform(0, 6.28)))
    for i, (px, py, r) in enumerate([(3.9, -14, 0.55), (1.2, -6, 0.4),
                                     (2.8, 5.5, 0.7), (0.9, 12, 0.5),
                                     (3.4, 16, 0.45), (1.9, -19, 0.6),
                                     (2.2, 24, 0.5)]):
        _cyl("Stain%d" % i, (px, py, 0.003), r, 0.004, m_stain, verts=20)


def build_led_board():
    """Electronic departure board hanging over the platform (flickering)."""
    m_dark = make_simple_mat("BoardHousing", (0.02, 0.02, 0.022), 0.4)
    # housing hung from the ceiling near the boarding door
    _box("BoardHousing", (2.2, -38.0, 2.75), (0.18, 3.2, 0.55), m_dark)
    _box("BoardScreen", (2.10, -38.0, 2.75), (0.02, 3.0, 0.42),
         make_simple_mat("BoardScreenDark", (0.01, 0.008, 0.005), 0.3))
    mat, em = make_led_board_mat()
    # amber text on the screen (faces -X, toward the platform walkway)
    _text("BoardText1", "23:47   LAST TRAIN", (2.08, -38.0, 2.83), 0.13, mat,
          rot=(math.radians(90), 0, math.radians(-90)))
    _text("BoardText2", "SERVICE  SUSPENDED", (2.08, -38.0, 2.66), 0.11, mat,
          rot=(math.radians(90), 0, math.radians(-90)))
    # hanging rods up to the ceiling (housing top ~3.02, ceiling bottom 3.2)
    m_rod = make_simple_mat("BoardRod", (0.10, 0.10, 0.11), 0.4, 0.8)
    for ry in (-39.2, -36.8):
        _cyl("BoardRod", (2.2, ry, 3.11), 0.015, 0.18, m_rod, verts=8)
    return em


# generated by _tmp_graf.py (deleted after the run) -> tex/graffiti/*.png.
# name -> (texture, col_a, col_b). The colour pair is kept only for the
# fallback path; the texture already carries the paint.
_GRAFFITI_TEX = {
    "Graffiti0": "g0", "Graffiti1": "g1", "Graffiti2": "g2",
    "GraffitiTag": "gtag",
}


def make_graffiti_mat(name, col_a, col_b):
    """Spray-paint decal driven by a real RGBA scan.

    Was procedural: Base Color from a Mix node and Alpha from a Math node.
    NEITHER survives glTF export, so every decal shipped as a flat 0.8 grey
    rectangle on the wall -- the 'horrible and out of place' surfaces in the
    rendered frames. An RGBA image exports both channels directly: RGB is the
    paint, A is the blob+mist mask that lets the wall show through.

    Alpha needs BLEND (not the default OPAQUE) or glTF writes alphaMode
    OPAQUE and the transparent surround renders as a solid box again."""
    m = bpy.data.materials.get(name)
    if m is not None:
        bpy.data.materials.remove(m)
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (700, 0)
    b = nt.nodes.new("ShaderNodeBsdfPrincipled")
    b.location = (400, 0)
    b.inputs["Roughness"].default_value = 0.55
    nt.links.new(b.outputs["BSDF"], out.inputs["Surface"])

    png = _tex("graffiti/%s.png" % _GRAFFITI_TEX.get(name, "g0"))
    if os.path.exists(png):
        tc = nt.nodes.new("ShaderNodeTexCoord")
        tc.location = (-800, 0)
        img = nt.nodes.new("ShaderNodeTexImage")
        img.location = (-500, 0)
        img.image = bpy.data.images.load(png, check_existing=True)
        nt.links.new(tc.outputs["UV"], img.inputs["Vector"])
        nt.links.new(img.outputs["Color"], b.inputs["Base Color"])
        nt.links.new(img.outputs["Alpha"], b.inputs["Alpha"])
        # BLEND/HASHED so the alpha channel is honoured on export
        for attr, val in (("surface_render_method", "BLENDED"),
                          ("blend_method", "BLEND")):
            try:
                setattr(m, attr, val)
            except Exception:
                pass
        try:
            m.show_transparent_back = False
        except Exception:
            pass
        return m

    # fallback: flat paint colour (exports correctly, unlike the old Mix)
    b.inputs["Base Color"].default_value = (*col_a, 1)
    return m


def _build_graffiti():
    """Spray-paint character on the station: throwies + tags on the back wall
    (caught by the beat-1 right glance), pillar tags on the walkway side, and
    faded pieces on the trough wall visible above/beyond the stopped train."""
    cols = (((0.42, 0.05, 0.24), (0.06, 0.26, 0.42)),    # magenta/teal
            ((0.48, 0.34, 0.03), (0.38, 0.07, 0.03)),    # amber/rust
            ((0.06, 0.34, 0.15), (0.04, 0.15, 0.34)))    # green/blue
    mats = [make_graffiti_mat("Graffiti%d" % i, *c)
            for i, c in enumerate(cols)]
    tag_m = make_graffiti_mat("GraffitiTag", (0.62, 0.60, 0.54),
                              (0.34, 0.08, 0.08))
    # --- back wall (interior face x=4.975, faces -X): decals 6 mm off ---
    bx = 4.969
    _box("GraffitiThrowie0", (bx, -26.0, 1.30), (0.004, 1.50, 1.10), mats[0],
         rot=(math.radians(7), 0, 0))
    _box("GraffitiThrowie1", (bx, -12.0, 1.50), (0.004, 1.20, 1.30), mats[1],
         rot=(math.radians(-5), 0, 0))
    _box("GraffitiThrowie2", (bx, 2.0, 1.20), (0.004, 1.70, 0.90), mats[2],
         rot=(math.radians(4), 0, 0))
    # drips hanging off the blobs
    _box("GraffitiDrip0a", (bx, -26.3, 0.55), (0.003, 0.030, 0.50), mats[0])
    _box("GraffitiDrip0b", (bx, -25.7, 0.50), (0.003, 0.020, 0.40), mats[0])
    _box("GraffitiDrip2a", (bx, 1.6, 0.50), (0.003, 0.025, 0.55), mats[2])
    # handstyle tags (slightly tilted so they do not read as signage)
    _text("GraffitiTag1", "HE WAITS", (4.972, -21.3, 1.70), 0.22, tag_m,
          rot=(math.radians(90), 0, math.radians(-87)))
    _text("GraffitiTag2", "NO 23:47", (4.972, -6.0, 1.90), 0.18, tag_m,
          rot=(math.radians(90), 0, math.radians(-93)))
    # --- pillar tags (walkway-side face x=2.075) ---
    _box("GraffitiPillar0", (2.071, -18.0, 1.35), (0.004, 0.40, 0.95),
         mats[1], rot=(math.radians(3), 0, 0))
    _box("GraffitiPillar1", (2.071, -24.0, 1.25), (0.004, 0.38, 0.85),
         mats[2], rot=(math.radians(-4), 0, 0))
    # --- trough wall (face x=-4.175, faces +X): seen beyond/above the train ---
    _box("GraffitiTrough0", (-4.169, -28.0, 1.60), (0.004, 2.20, 1.60),
         mats[0], rot=(math.radians(-6), 0, 0))
    _box("GraffitiTrough1", (-4.169, -8.0, 2.70), (0.004, 1.80, 1.00),
         mats[2], rot=(math.radians(5), 0, 0))


def _build_vending():
    """Glowing vending machine against the back wall near the door approach --
    dead-centre of the beat-1 right glance and a pool of light on the wall."""
    vx, vy = 4.55, -19.5
    body_m = make_simple_mat("VendBody", (0.10, 0.13, 0.12), 0.45, 0.55)
    dark_m = make_simple_mat("VendDark", (0.02, 0.02, 0.022), 0.5)
    glass_m = make_window_glass_mat("VendGlass")
    sign_m = make_emission_mat("VendSign", (0.55, 0.85, 1.0), 3.5)
    strip_m = make_emission_mat("VendStrip", (1.0, 0.75, 0.35), 2.0)
    # cabinet shell (open front so the lit interior reads through the glass)
    _box("VendBack", (vx + 0.30, vy, 0.95), (0.10, 0.98, 1.90), body_m)
    _box("VendSideF", (vx, vy - 0.45, 0.95), (0.72, 0.08, 1.90), body_m)
    _box("VendSideB", (vx, vy + 0.45, 0.95), (0.72, 0.08, 1.90), body_m)
    _box("VendTop", (vx, vy, 1.86), (0.72, 0.98, 0.08), body_m)
    _box("VendBottom", (vx, vy, 0.06), (0.72, 0.98, 0.12), dark_m)
    _box("VendFrontLow", (vx - 0.36, vy - 0.10, 0.42), (0.03, 0.66, 0.62),
         body_m)
    _box("VendFrontRight", (vx - 0.36, vy + 0.30, 0.97), (0.03, 0.24, 1.70),
         body_m)
    # glass door over the product cavity
    _box("VendGlassDoor", (vx - 0.37, vy - 0.12, 1.28), (0.012, 0.62, 1.10),
         glass_m)
    # interior light + three rows of slightly emissive products
    _point_light("VendLight", (vx - 0.15, vy - 0.10, 1.30), 8,
                 (0.85, 0.92, 1.0), 0.06)
    prod_cols = ((0.50, 0.07, 0.05), (0.05, 0.18, 0.45), (0.55, 0.40, 0.04))
    for ri, rz in enumerate((0.92, 1.24, 1.56)):
        pm = make_emission_mat("VendProd%d" % ri, prod_cols[ri], 0.5)
        _box("VendShelf%d" % ri, (vx - 0.15, vy - 0.12, rz - 0.14),
             (0.30, 0.66, 0.015), dark_m)
        for ci in range(4):
            _box("VendProd%d_%d" % (ri, ci),
                 (vx - 0.18, vy - 0.36 + ci * 0.16, rz),
                 (0.10, 0.09, 0.24), pm)
    # control panel, button strip, return bin, header sign
    _box("VendPanel", (vx - 0.372, vy + 0.30, 1.30), (0.02, 0.20, 0.55),
         dark_m)
    _box("VendBtnStrip", (vx - 0.384, vy + 0.30, 1.38), (0.008, 0.05, 0.30),
         strip_m)
    _box("VendReturn", (vx - 0.372, vy - 0.10, 0.42), (0.02, 0.40, 0.16),
         dark_m)
    _box("VendSignBox", (vx - 0.30, vy, 1.95), (0.10, 0.94, 0.10), sign_m)


def build_train(mat_set):
    """Five-car train: thin-shell bodies, flush glass/doors, lead cab with
    headlights + destination display, tail lights, walk-through gangways."""
    body, glass, dark, chrome, pole_m, handle_m, seat_m, floor_m, wall_m, \
        ceil_m = mat_set
    root = bpy.data.objects.new("TrainRoot", None)
    bpy.context.collection.objects.link(root)

    def parent(o):
        o.parent = root
        return o

    # ---- exterior shells (all cars) ----
    for ci in range(N_CARS):
        y0, y1 = CAR_Y0S[ci], CAR_Y1S[ci]
        tag = str(ci + 1)
        cy = (y0 + y1) / 2
        length = y1 - y0
        cx = (TRAIN_FACE_X + TRAIN_FAR_X) / 2
        w = TRAIN_FACE_X - TRAIN_FAR_X
        body_ob = parent(_box("TrainBody" + tag, (cx, cy, 1.0), (w, length, 2.6), body))
        # hollow the body: without a cavity the interior objects float inside
        # a solid box and Cycles renders the body's inner faces over the whole
        # cabin (Workbench culls backfaces, so check frames hid this).
        # Cavity leaves ~0.06 m skins (thin shell, per reference); window/door
        # cuts then tunnel through the skins as real openings.
        cav = _box("BodyCav" + tag, (-1.6, cy, 1.13), (2.78, length - 0.12, 2.14))
        mod = body_ob.modifiers.new("cav", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cav
        for o in bpy.data.objects:
            o.select_set(False)
        body_ob.select_set(True)
        bpy.context.view_layer.objects.active = body_ob
        bpy.ops.object.modifier_apply(modifier="cav")
        bpy.data.objects.remove(cav, do_unlink=True)
        # rounded roof: cylinder centred ON the body top so the dome meets the
        # flanks flush at the corner line, then everything below the top is
        # cut away. (A full flattened cylinder floated above the body read as
        # a separate pill, and its end cap was coplanar with the rear face ->
        # z-fighting moire.) Cut plane 2 mm above the body top avoids both.
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=w / 2, depth=length,
                                            location=(cx, cy, 2.30),
                                            rotation=(math.radians(90), 0, 0))
        roof = bpy.context.active_object
        roof.name = "TrainRoof" + tag
        roof.scale = (1.0, 0.30, 1.0)   # flatten vertically (local Y -> world Z)
        roof.data.materials.append(make_simple_mat("MetroTrainRoof" + tag,
                                                   (0.30, 0.31, 0.30), 0.55, 0.25))
        cut = _box("RoofCut" + tag, (cx, cy, -1.198), (w + 2, length + 2, 7.0))
        mod = roof.modifiers.new("roofcut", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cut
        for o in bpy.data.objects:
            o.select_set(False)
        roof.select_set(True)
        bpy.context.view_layer.objects.active = roof
        bpy.ops.object.modifier_apply(modifier="roofcut")
        bpy.data.objects.remove(cut, do_unlink=True)
        # smooth the dome arc, keep the end-cap edges crisp
        try:
            bpy.ops.object.shade_auto_smooth(angle=math.radians(35))
        except Exception:
            bpy.ops.object.shade_smooth()
        parent(roof)
        parent(_box("TrainSkirt" + tag, (cx, cy, -0.35), (w - 0.1, length - 0.4, 0.3), dark))

    # ---- interiors (all five cars; the camera walks 1 -> 5) ----
    for ci in range(N_CARS):
        y0, y1 = CAR_Y0S[ci], CAR_Y1S[ci]
        tag = str(ci + 1)
        door_ys = _car_doors(ci)
        length = y1 - y0
        cy = (y0 + y1) / 2
        # floor + ceiling
        # floor reaches the door plane (x=-0.13): no gap between floor edge
        # and the doorway; ceiling spans wall-to-wall (2.78) so no slot leaks
        # between the ceiling slab and the interior walls
        # floor SPANS THE INTERIOR CAVITY, not the old -2.94..-0.13 box: that
        # ran 2 cm PAST the platform-side exterior face (TRAIN_FACE_X -0.15),
        # so the slab poked out through the train's side (user 2026-12-19).
        # -2.98..-0.22 now tucks each edge 1 cm INSIDE the wall slabs.
        parent(_box("CarFloor" + tag, (-1.60, cy, 0.02), (2.76, length, 0.04), floor_m))
        parent(_box("CarCeil" + tag, (-1.6, cy, TRAIN_CEIL_Z), (2.78, length, 0.05), ceil_m))
        # side walls (near = platform side with door gaps; far = solid + windows)
        _build_side_walls(tag, y0, y1, door_ys, wall_m, dark, parent,
                          open_y0=(ci > 0), open_y1=(ci < N_CARS - 1))
        # real window cut-outs through body + walls, transmissive panes, trims
        _build_windows(tag, y0, y1, door_ys, glass, dark, parent)
        # longitudinal bench seats along both walls
        _build_seats(tag, y0, y1, door_ys, seat_m, dark, parent)
        # stanchion poles + overhead rails + hanging handles
        _build_poles_rails(tag, y0, y1, pole_m, chrome, handle_m, parent)
        # LED ceiling strips (flicker-animated) + their area lights
        _build_led_strips(tag, y0, y1, parent)
        # trim detail: coving, seams, vents, speakers
        _build_car_details(tag, y0, y1, wall_m, dark, parent)

    # ---- sliding door panels + frames (car A platform-side doorways) ----
    door_m = make_simple_mat("MetroDoor", (0.38, 0.16, 0.10), 0.45, 0.3)  # oxide red
    seal_m = make_simple_mat("DoorSeal", (0.015, 0.015, 0.016), 0.9)
    thresh_m = make_simple_mat("DoorThreshold", (0.16, 0.16, 0.17), 0.4, 0.7)
    btn_m = make_emission_mat("DoorBtn", (1.0, 0.45, 0.08), 3.0)
    door_list = []
    for ci in range(N_CARS):
        for dy in _car_doors(ci):
            dtag = ("%d%s" % (ci + 1,
                              "C" if ci == 0 else
                              ("A" if dy < CAR_Y0S[ci] + 9.0 else "B")))
            door_list.append((dy, dtag))
    for dy, dtag in door_list:
        for side, sgn in (("L", -1), ("R", 1)):
            # panels sit FLUSH with the body face (-0.15), sliding in the skin
            # panel reaches z=-0.04 (overlaps the sill) and z=2.14 (meets the
            # header seal): no light gap under or over the doors
            # Panels sit FLUSH at rest and only come out proud WHILE sliding
            # (user 2026-12-19: "doors to be flush with the outside and only
            # during opening, they come out proud and slide sideways and once
            # closed, they go back"). The panel is built at x=-0.18, which is
            # exactly inside the 0.06 m body skin (-0.21..-0.15), so its outer
            # face is flush with the exterior at TRAIN_FACE_X (-0.15).
            # _anim_doors steps it OUT to -0.115 before it travels, because
            # sliding while flush would cut it straight through the wall slabs.
            panel = parent(_box("DoorPanel%s%s" % (dtag, side),
                                (-0.18, dy + sgn * 0.375, 1.05),
                                (0.06, 0.75, 2.18), door_m))
            # window hole through the panel, cut at the closed position so the
            # opening travels with the panel as it retracts
            cut = _box("DoorPanelCut", (-0.18, dy + sgn * 0.375, 1.55),
                       (0.20, 0.54, 0.68))
            mod = panel.modifiers.new("panelcut", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = cut
            for o in bpy.data.objects:
                o.select_set(False)
            panel.select_set(True)
            bpy.context.view_layer.objects.active = panel
            bpy.ops.object.modifier_apply(modifier="panelcut")
            bpy.data.objects.remove(cut, do_unlink=True)
            # transmissive pane inset in the hole; parented so it follows the
            # panel when the door retracts. matrix_parent_inverse cancels the
            # panel's non-uniform scale -- a plain parent would squash the
            # pane to a ~0.5 mm sliver inside the 54 cm hole
            # pane fills the panel thickness and overlaps the 0.54x0.68 hole
            # by 1 cm all round (the old 1 cm gasket gap leaked light)
            gw = _box("DoorWin%s%s" % (dtag, side),
                      (-0.18, dy + sgn * 0.375, 1.55),
                      (0.06, 0.56, 0.70), glass)
            gw.parent = panel
            bpy.context.view_layer.update()
            gw.matrix_parent_inverse = panel.matrix_world.inverted()
        # ---- FAR-side doors (user 2026-12-19: "doors are usually both sides of
        # the carriage, and open only on the platform side") ----
        # A real carriage has doors both sides; only the platform side ever
        # opens. The far face is TRAIN_FAR_X (-3.05) with its skin at
        # -3.05..-2.99, so a 0.06 m panel centred at -3.02 is flush with it.
        # DoorCut already tunnels the body at every doorway (it spans x
        # -3.1..-0.1), so this fills the matching far-side opening instead of
        # leaving a hole through to the platform. These are NOT animated: the
        # _anim_doors lookup matches "DoorPanel<tag><side>" exactly, and these
        # are named "DoorPanelFar...", so they stay shut for the whole ride.
        for side, sgn in (("L", -1), ("R", 1)):
            fp = parent(_box("DoorPanelFar%s%s" % (dtag, side),
                             (-3.02, dy + sgn * 0.375, 1.05),
                             (0.06, 0.75, 2.18), door_m))
            fcut = _box("DoorPanelCutF", (-3.02, dy + sgn * 0.375, 1.55),
                        (0.20, 0.54, 0.68))
            fmod = fp.modifiers.new("panelcutf", "BOOLEAN")
            fmod.operation = "DIFFERENCE"
            fmod.object = fcut
            for o in bpy.data.objects:
                o.select_set(False)
            fp.select_set(True)
            bpy.context.view_layer.objects.active = fp
            bpy.ops.object.modifier_apply(modifier="panelcutf")
            bpy.data.objects.remove(fcut, do_unlink=True)
            fgw = _box("DoorWinFar%s%s" % (dtag, side),
                       (-3.02, dy + sgn * 0.375, 1.55),
                       (0.06, 0.56, 0.70), glass)
            fgw.parent = fp
            bpy.context.view_layer.update()
            fgw.matrix_parent_inverse = fp.matrix_world.inverted()
            parent(_box("DoorJambFar%s%s" % (dtag, side),
                        (-2.965, dy + sgn * 0.78, 1.075),
                        (0.05, 0.07, 2.15), seal_m))
        for side, sgn in (("L", -1), ("R", 1)):
            parent(_box("DoorJamb%s%s" % (dtag, side),
                        (-0.235, dy + sgn * 0.78, 1.075),
                        (0.05, 0.07, 2.15), seal_m))
        parent(_box("DoorHeader" + dtag, (-0.235, dy, 2.17),
                    (0.05, 1.62, 0.06), seal_m))
        parent(_box("DoorTrack" + dtag, (-0.245, dy, 2.215),
                    (0.04, 3.1, 0.06), thresh_m))
        parent(_box("DoorThreshold" + dtag, (-0.22, dy, 0.052),
                    (0.22, 1.5, 0.024), thresh_m))
        # sill seals the doorway bottom: DoorCut runs down to z=-0.2, so
        # without this there is an open slot under every closed door
        parent(_box("DoorSill" + dtag, (-0.215, dy, 0.0),
                    (0.17, 1.62, 0.12), thresh_m))
        for side, sgn in (("L", -1), ("R", 1)):
            parent(_box("DoorBtn%s%s" % (dtag, side),
                        (-0.235, dy + sgn * 0.95, 1.15),
                        (0.03, 0.07, 0.12), btn_m))
    # boolean: tunnel every car body at its doorways so the doors (and the
    # closed-door windows) see through to the platform side.
    # WallFar gets the SAME cut (user 2026-12-19: "unanimated doors on the other
    # side are still inside wall panels, you need to cut the panels"). The near
    # wall is built in segments that already skip the doorways, but the FAR wall
    # is one solid slab spanning the whole car -- so the far door panels sat
    # INSIDE it and were invisible from the carriage. Cutting WallFar opens the
    # matching far-side doorway.
    for ci in range(N_CARS):
        tag = str(ci + 1)
        targets = [bpy.data.objects.get("TrainBody" + tag),
                   bpy.data.objects.get("WallFar" + tag)]
        for dy in _car_doors(ci):
            cut = _box("DoorCut", (-1.6, dy, 0.975), (3.0, 1.5, 2.35))
            for ob in targets:
                if ob is None:
                    continue
                mod = ob.modifiers.new("doorcut", "BOOLEAN")
                mod.operation = "DIFFERENCE"
                mod.object = cut
                for o in bpy.data.objects:
                    o.select_set(False)
                ob.select_set(True)
                bpy.context.view_layer.objects.active = ob
                bpy.ops.object.modifier_apply(modifier="doorcut")
            bpy.data.objects.remove(cut, do_unlink=True)
    # boolean: real walk-through holes in the body end caps at every gangway
    for gi in range(N_CARS - 1):
        for tn, yy in (("TrainBody%d" % (gi + 1), CAR_Y1S[gi] - 0.02),
                       ("TrainBody%d" % (gi + 2), CAR_Y0S[gi + 1] + 0.02)):
            ob = bpy.data.objects.get(tn)
            cut = _box("GangCut", (-1.6, yy, 1.05), (1.0, 0.30, 2.10))
            mod = ob.modifiers.new("gangcut", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = cut
            for o in bpy.data.objects:
                o.select_set(False)
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier="gangcut")
            bpy.data.objects.remove(cut, do_unlink=True)
    # (the surface-mounted exterior window band is gone: the side walls now
    #  have real cut-outs with transmissive panes -- see _build_windows)

    # ---- lead cab (car 5): windscreen, headlights, destination display ----
    dest_m = make_emission_mat("DestDisp", (1.0, 0.55, 0.10), 4.0)
    tail_m = make_emission_mat("TailLight", (1.0, 0.06, 0.03), 12.0)
    hl_m = make_emission_mat("HeadlightLamp", (1.0, 0.95, 0.85), 40.0)
    ey = CAR_Y1S[N_CARS - 1]
    cut = _box("CabCut5", (-1.6, ey - 0.05, 1.60), (2.00, 0.30, 0.90))
    ob = bpy.data.objects.get("TrainBody5")
    if ob is not None:
        mod = ob.modifiers.new("cabcut", "BOOLEAN")
        mod.operation = "DIFFERENCE"
        mod.object = cut
        for o in bpy.data.objects:
            o.select_set(False)
        ob.select_set(True)
        bpy.context.view_layer.objects.active = ob
        bpy.ops.object.modifier_apply(modifier="cabcut")
    bpy.data.objects.remove(cut, do_unlink=True)
    parent(_box("CabGlass5", (-1.6, ey - 0.05, 1.60), (1.98, 0.012, 0.88), glass))
    ry = ey + 0.006
    parent(_box("CabTrimT5", (-1.6, ry, 2.075), (2.12, 0.012, 0.05), seal_m))
    parent(_box("CabTrimB5", (-1.6, ry, 1.125), (2.12, 0.012, 0.05), seal_m))
    parent(_box("CabTrimL5", (-2.635, ry, 1.60), (0.05, 0.012, 1.00), seal_m))
    parent(_box("CabTrimR5", (-0.565, ry, 1.60), (0.05, 0.012, 1.00), seal_m))
    # destination display over the windscreen (faces +Y, the approach side)
    parent(_box("DestDisp5", (-1.6, ey + 0.005, 2.20), (0.90, 0.010, 0.14), dest_m))
    # PARENTED: an unparented text object is left behind when TrainRoot
    # departs and slides backwards through the car ceilings -- the
    # "lettering clips through the roof" bug (user report, 2026-12-19)
    parent(_text("DestText5", "LAST TRAIN", (-1.6, ey + 0.018, 2.20), 0.105,
                 make_simple_mat("DestTextM5", (0.03, 0.015, 0.0), 0.4),
                 rot=(math.radians(90), 0, math.radians(180))))
    # headlights: emissive lamps + real spots that light the approach tunnel
    for hx in (-0.75, -2.45):
        parent(_cyl("HeadlightLamp", (hx, ey + 0.012, 0.62), 0.09, 0.02, hl_m,
                    rot=(math.radians(90), 0, 0), verts=14))
        parent(_spot_light("HeadlightSpot", (hx, ey + 0.06, 0.62), 900,
                           (1.0, 0.93, 0.80), spot_size=28, blend=0.4,
                           rot=(math.radians(90), 0, 0)))
    # cab interior silhouette: dash + two seats (seen through the glass)
    parent(_box("Dash5", (-1.6, ey - 0.75, 0.92), (2.2, 0.55, 0.45), dark))
    for sx in (-1.05, -2.15):
        parent(_box("CabSeat5", (sx, ey - 1.70, 0.55), (0.50, 0.50, 0.12), dark))
        parent(_box("CabSeatB5", (sx, ey - 1.95, 0.85), (0.50, 0.10, 0.55), dark))
    # coupler + wipers
    parent(_box("Coupler5", (-1.6, ey + 0.15, -0.10), (0.45, 0.35, 0.28), dark))
    for wx in (-2.05, -1.15):
        parent(_box("Wiper5", (wx, ey + 0.02, 1.38), (0.02, 0.02, 0.55), dark,
                    rot=(math.radians(-25), 0, math.radians(12))))
    # ---- cab partition (car 5): crew-only bulkhead -- the public can't pass ----
    ppy = ey - 2.7    # ~43.3: passenger area ends, cab vestibule + dash begin
    part_m = make_simple_mat("CabPartM5", (0.55, 0.57, 0.54), 0.6)
    parent(_box("CabPart5", (-1.6, ppy, 1.1), (2.6, 0.08, 2.2), part_m))
    parent(_box("CabDoor5", (-2.05, ppy - 0.05, 1.05), (0.78, 0.04, 2.0), dark))
    parent(_box("CabDoorWin5", (-2.05, ppy - 0.07, 1.55), (0.42, 0.02, 0.50), glass))
    parent(_box("CabDoorBar5", (-2.05, ppy - 0.09, 1.05), (0.50, 0.03, 0.05), seal_m))
    # ---- tail end (car 1): red tail lights ----
    ey = CAR_Y0S[0]
    for tx in (-2.35, -0.85):
        parent(_cyl("TailLight", (tx, ey - 0.012, 0.55), 0.06, 0.02,
                    tail_m, rot=(math.radians(90), 0, 0), verts=12))
        parent(_point_light("TailGlow", (tx, ey - 0.12, 0.55), 6,
                            (1.0, 0.08, 0.04), radius=0.06))

    # ---- gangways between cars: HOLLOW bellows tubes + a faint light each.
    # (The old solid boxes swallowed the light and blocked the sightline down
    #  the train; tubes keep the rubber-bellows read AND the view through --
    #  the look-back reveal depends on seeing the tail car's eyes from car 5.)
    for gi in range(N_CARS - 1):
        gy = (CAR_Y1S[gi] + CAR_Y0S[gi + 1]) / 2
        gl = CAR_Y0S[gi + 1] - CAR_Y1S[gi] + 0.04   # overlap into the trims
        # bellows edges rounded, not razor-sharp boxes (user 2026-12-19)
        for side, sx in (("L", -2.095), ("R", -1.105)):
            _bevel(parent(_box("Bellows%s%d" % (side, gi), (sx, gy, 1.06),
                               (0.03, gl, 2.12), dark)), 0.028)
        _bevel(parent(_box("BellowsT%d" % gi, (-1.6, gy, 2.085),
                           (1.02, gl, 0.03), dark)), 0.028)
        _bevel(parent(_box("BellowsB%d" % gi, (-1.6, gy, 0.025),
                           (1.02, gl, 0.03), dark)), 0.028)
        # 6.0 here sat IN the inter-car gap and flooded BOTH cars' interiors
        # through the open bellows (user: "lights leaking into carriages
        # somewhere from gangways"). The bellows are see-through by design --
        # the look-back reveal depends on it -- so the fix is to stop the gap
        # being a lamp: dim accent only.
        parent(_point_light("GangwayGlow%d" % gi, (-1.6, gy, 1.90), 1.2,
                            (1.0, 0.72, 0.45), 0.08))

    # ---- bogies / wheels in the shadow gap (two per car) ----
    for ci in range(N_CARS):
        for by in (CAR_Y0S[ci] + 3.5, CAR_Y1S[ci] - 3.5):
            parent(_box("Bogie", (-1.6, by, -0.75), (2.0, 1.6, 0.35), dark))
            for wx in (-2.4, -0.8):
                for wy in (-0.55, 0.55):
                    parent(_cyl("Wheel", (wx, by + wy, -0.72), 0.24, 0.09, dark,
                                rot=(0, math.radians(90), 0), verts=14))

    # ---- storytelling props (creative pass 2026-12-17) ----
    # a phone left on a car-2 seat, screen still lit -- dies as the camera passes
    ph_m = make_emission_mat("PhoneScreen", (0.75, 0.85, 1.0), 6.0)
    ph_body_m = make_simple_mat("PhoneBody", (0.015, 0.015, 0.018), 0.25, 0.4)
    # a real phone, not a glowing white box: dark glossy slab, screen face up
    parent(_box("PhoneBody", (-2.55, -20.3, 0.521), (0.074, 0.152, 0.012), ph_body_m))
    parent(_box("PhoneScreen", (-2.55, -20.3, 0.5285), (0.062, 0.132, 0.003), ph_m))
    parent(_point_light("PhoneGlow", (-2.50, -20.3, 0.60), 1.2,
                        (0.75, 0.85, 1.0), 0.05))
    # handprints on the OUTSIDE of a car-3 far window -- nobody boarded here
    hp_m = bpy.data.materials.new("HandPrint")
    hp_m.use_nodes = True
    # Base Color was never assigned, so it exported at Blender's 0.8 default and
    # the four handprints rendered as light-GREY blobs on the glass -- the same
    # unset-default failure mode as the wraith. Grime on the outside of a window
    # is dark, slightly warm and matte, so it smudges rather than glints.
    _hp = hp_m.node_tree.nodes["Principled BSDF"]
    _hp.inputs["Base Color"].default_value = (0.085, 0.075, 0.065, 1)
    _hp.inputs["Roughness"].default_value = 0.85
    _hp.inputs["Alpha"].default_value = 0.55
    for k, (hy_, hz_) in enumerate(((-0.45, 1.35), (-0.26, 1.58),
                                    (-0.06, 1.42), (0.07, 1.64))):
        parent(_sphere("HandPrint%d" % k, (-3.056, hy_, hz_), 0.045, hp_m,
                       scale=(0.25, 1.0, 1.5)))
    # emergency hammer boxes by two doorways
    hbx_m = make_simple_mat("HammerBox", (0.45, 0.05, 0.03), 0.5)
    for hbx, hby in ((-0.30, BOARD_DOOR_Y - 1.15),
                     (-0.30, CAR_Y0S[2] + 4.5 + 1.15)):
        parent(_box("HammerBox", (hbx, hby, 1.15), (0.05, 0.20, 0.28), hbx_m))
    return root


def _window_ys(y0, y1, door_ys):
    """Unified window grid: 2.5 m pitch, skipping door zones -- used for the
    cut-outs, panes, trims and seam placement so everything lines up."""
    out = []
    wy = y0 + 1.25
    while wy < y1 - 1.0:
        if not any(abs(wy - d) < 1.2 for d in door_ys):
            out.append(wy)
        wy += 2.5
    return out


def _build_windows(tag, y0, y1, door_ys, glass_m, dark, parent):
    """Real see-through windows: boolean holes through the body skin and both
    interior walls at the unified grid, transmissive panes inset in the wall
    slabs (0.01 gasket gap all round), dark trim rings on the interior faces.
    The lit interior then reads from the platform through the glass -- and the
    dark platform reads from inside."""
    targets = ["TrainBody" + tag, "WallFar" + tag]
    targets += [o.name for o in bpy.data.objects
                if o.name.startswith("WallSeg" + tag)]
    wi = 0
    for wy in _window_ys(y0, y1, door_ys):
        cut = _box("WinCut", (-1.6, wy, 1.5), (3.3, 1.30, 0.85))
        for tn in targets:
            ob = bpy.data.objects.get(tn)
            if ob is None:
                continue
            mod = ob.modifiers.new("wcut", "BOOLEAN")
            mod.operation = "DIFFERENCE"
            mod.object = cut
            for o in bpy.data.objects:
                o.select_set(False)
            ob.select_set(True)
            bpy.context.view_layer.objects.active = ob
            bpy.ops.object.modifier_apply(modifier="wcut")
        bpy.data.objects.remove(cut, do_unlink=True)
        wi += 1
        # Panes fill the FULL wall depth (body skin 0.06 + interior panel
        # 0.05 = 0.11 m) and overlap the 1.30x0.85 cut-out by 2 cm all round:
        # no gasket gap, no light leak. Outer faces FLUSH with the body skins
        # (-0.15 / -3.05) per reference.
        parent(_box("WinPaneN%s%d" % (tag, wi), (-0.205, wy, 1.5),
                    (0.11, 1.34, 0.89), glass_m))
        parent(_box("WinPaneF%s%d" % (tag, wi), (-2.995, wy, 1.5),
                    (0.11, 1.34, 0.89), glass_m))
        # NO interior trim rings. These were four protruding strips per window
        # per side sitting ON the interior wall face, and they are exactly the
        # "edges inside the carriages" the user has reported repeatedly:
        # 8 strips x 2 sides x every window = a raised picture-frame around each
        # pane. The pane already fills the full wall depth (body skin 0.06 +
        # interior panel 0.05) and overlaps the cut-out by 2 cm, so the reveal
        # is closed without them -- the wall reads as one flat surface with a
        # flush pane in it.


def _build_side_walls(tag, y0, y1, door_ys, wall_m, dark, parent,
                      open_y0=False, open_y1=False):
    """Platform-side wall built in segments with door gaps. Windows are real
    cut-outs handled by _build_windows (called right after)."""
    xw = IN_WALL_NEAR + 0.025  # wall centre x: 0.05 m panel FLUSH against the
                               # body inner skin (-0.21); interior face exactly
                               # at IN_WALL_NEAR (-0.26). The old -0.025 offset
                               # left a 5 cm air channel between skin and wall
                               # (the interior/exterior light-leak path)
    # segments between doors
    edges = [y0]
    for dy in sorted(door_ys):
        edges += [dy - 0.75, dy + 0.75]
    edges.append(y1)
    seg = 0
    for k in range(0, len(edges) - 1, 2):
        a, bnd = edges[k], edges[k + 1]
        if bnd - a < 0.05:
            continue
        cy = (a + bnd) / 2
        # height 2.26 overlaps the ceiling slab (bottom 2.225): no slot above
        parent(_box("WallSeg%s%d" % (tag, seg), (xw, cy, 1.13),
                    (0.05, bnd - a, 2.26), wall_m))
        # ad panel strip above the window band (the empty teal strip was the
        # "no ads on the ad strip" complaint) + thin route-map line above it
        if bnd - a > 1.2:
            _build_ad_strip(tag, seg, a + 0.15, bnd - 0.15,
                            IN_WALL_NEAR, -1, parent)
            parent(_box("RouteMap%s%d" % (tag, seg),
                        (IN_WALL_NEAR - 0.006, cy, 2.19),
                        (0.012, bnd - a - 0.3, 0.03),
                        make_emission_mat("RouteMap%d_%s" % (seg, tag),
                                          (0.25, 0.62, 0.68), 1.1)))
        seg += 1
    # vertical panel seams on the near wall (skip doorways + window zones)
    win_ys = _window_ys(y0, y1, door_ys)
    y = y0 + 1.0
    i = 0
    while y < y1 - 0.5:
        if (not any(abs(y - dy) < 0.95 for dy in door_ys)
                and not any(abs(y - wy) < 0.75 for wy in win_ys)):
            parent(_box("Seam%s%d" % (tag, i), (IN_WALL_NEAR - 0.005, y, 1.13),
                        (0.006, 0.025, 2.26), dark))
        y += 2.0
        i += 1
    # far wall (solid, with windows)
    xf = IN_WALL_FAR - 0.025
    parent(_box("WallFar" + tag, (xf, (y0 + y1) / 2, 1.13),
                (0.05, y1 - y0, 2.26), wall_m))
    # full-length route-map strip above the far-wall window band
    parent(_box("RouteMapFar" + tag, (IN_WALL_FAR + 0.006, (y0 + y1) / 2, 2.19),
                (0.012, y1 - y0 - 1.0, 0.03),
                make_emission_mat("RouteMapFar" + tag, (0.25, 0.62, 0.68), 1.1)))
    # door_ys passed through so no poster lands over a far-side doorway
    _build_ad_strip(tag, 99, y0 + 0.5, y1 - 0.5, IN_WALL_FAR, 1, parent,
                    skip_ys=door_ys)
    # end walls: solid where the body cap closes the car, gangway-opening
    # trim (two side pieces + header) where cars couple
    if not open_y0:
        parent(_box("EndWallA0" + tag, (-1.6, y0 + 0.05, 1.13),
                    (2.78, 0.10, 2.26), wall_m))
    else:
        # trim framing the gangway opening: bevelled so the aperture is not a
        # set of sharp 90-degree edges (user 2026-12-19)
        _bevel(parent(_box("EndWallGA0" + tag, (-2.51, y0 + 0.05, 1.13),
                           (0.86, 0.10, 2.26), wall_m)), 0.02)
        _bevel(parent(_box("EndWallGB0" + tag, (-0.69, y0 + 0.05, 1.13),
                           (0.86, 0.10, 2.26), wall_m)), 0.02)
        _bevel(parent(_box("EndWallGH0" + tag, (-1.6, y0 + 0.05, 2.15),
                           (0.96, 0.10, 0.15), wall_m)), 0.02)
    if open_y1:
        _bevel(parent(_box("EndWallGA1" + tag, (-2.51, y1 - 0.05, 1.13),
                           (0.86, 0.10, 2.26), wall_m)), 0.02)
        _bevel(parent(_box("EndWallGB1" + tag, (-0.69, y1 - 0.05, 1.13),
                           (0.86, 0.10, 2.26), wall_m)), 0.02)
        _bevel(parent(_box("EndWallGH1" + tag, (-1.6, y1 - 0.05, 2.15),
                           (0.96, 0.10, 0.15), wall_m)), 0.02)
        # (the old GangwayMouth dark plane is gone -- it blocked the sightline
        #  down the train; the distant reveal needs to see through the gaps)
    else:
        parent(_box("EndWallA1" + tag, (-1.6, y1 - 0.05, 1.13), (2.78, 0.10, 2.26), wall_m))


def _build_seats(tag, y0, y1, door_ys, seat_m, dark, parent):
    """Longitudinal bench seats: molded pan + backrest against each wall,
    divided into ~0.55 m sections with gaps for poles."""
    seat_depth = 0.52
    seat_z = 0.46
    # wall interior faces are exactly IN_WALL_NEAR / IN_WALL_FAR (flush stack,
    # 2026-12-19): seat pans stand 2 cm off the wall, backrests touch it
    nx = IN_WALL_NEAR - 0.10 - seat_depth / 2 - 0.02
    fx = IN_WALL_FAR + 0.10 + seat_depth / 2 + 0.02
    y = y0 + 0.6
    idx = 0
    while y < y1 - 0.6:
        sec = 0.55
        if y + sec > y1 - 0.4:
            break
        # skip seat sections that would block a doorway
        blocked = any(abs(y + sec / 2 - dy) < 1.0 for dy in door_ys)
        if not blocked:
            # seat pan
            parent(_box("SeatPan%s%d" % (tag, idx), (nx, y + sec / 2, seat_z),
                        (seat_depth, sec - 0.06, 0.10), seat_m))
            # backrest (against wall, tilted back slightly)
            parent(_box("SeatBack%s%d" % (tag, idx),
                        (IN_WALL_NEAR - 0.06, y + sec / 2, seat_z + 0.30),
                        (0.10, sec - 0.06, 0.55), seat_m,
                        rot=(0, math.radians(8), 0)))
            parent(_box("SeatTrim%s%d" % (tag, idx),
                        (nx - seat_depth / 2 + 0.015, y + sec / 2, seat_z - 0.055),
                        (0.03, sec - 0.06, 0.05), dark))
            parent(_box("SeatPanF%s%d" % (tag, idx),
                        (fx, y + sec / 2, seat_z),
                        (seat_depth, sec - 0.06, 0.10), seat_m))
            parent(_box("SeatBackF%s%d" % (tag, idx),
                        (IN_WALL_FAR + 0.06, y + sec / 2, seat_z + 0.30),
                        (0.10, sec - 0.06, 0.55), seat_m,
                        rot=(0, math.radians(-8), 0)))
            parent(_box("SeatTrimF%s%d" % (tag, idx),
                        (fx + seat_depth / 2 - 0.015, y + sec / 2, seat_z - 0.055),
                        (0.03, sec - 0.06, 0.05), dark))
        y += sec
        idx += 1


def _build_poles_rails(tag, y0, y1, pole_m, chrome, handle_m, parent):
    """Chartreuse stanchion poles floor-to-ceiling, chrome overhead rails,
    yellow hanging handles every ~0.8 m."""
    # vertical poles at aisle edges + seat dividers
    pole_ys = list(range(int(y0) + 1, int(y1), 2))
    for px in (-0.98, -2.22):
        for py in pole_ys:
            # depth 2.26: pierces the floor slab and reaches the ceiling slab
            # (the old 2.2 m pole stopped 2.5 cm short of the ceiling)
            parent(_cyl("Pole%s" % tag, (px, py, 1.115), 0.025, 2.26, pole_m, verts=12))
            # socket connections: floor flange + collar, ceiling flange + collar
            parent(_cyl("PoleFlangeB%s" % tag, (px, py, 0.055), 0.055, 0.035,
                        chrome, verts=12))
            parent(_cyl("PoleCollarB%s" % tag, (px, py, 0.095), 0.038, 0.03,
                        chrome, verts=12))
            parent(_cyl("PoleFlangeT%s" % tag, (px, py, 2.205), 0.055, 0.035,
                        chrome, verts=12))
            parent(_cyl("PoleCollarT%s" % tag, (px, py, 2.165), 0.038, 0.03,
                        chrome, verts=12))
    # overhead chrome rails along both sides near the ceiling
    for rx in (-1.0, -2.2):
        parent(_cyl("OverheadRail" + tag, (rx, (y0 + y1) / 2, 2.02), 0.02,
                    y1 - y0 - 0.4, chrome, rot=(math.radians(90), 0, 0), verts=10))
        # socket hangers: rail-to-ceiling brackets every 2 m + rail collars
        hyh = y0 + 1.0
        while hyh < y1 - 0.5:
            parent(_cyl("RailHanger%s" % tag, (rx, hyh, 2.13), 0.011, 0.22,
                        chrome, verts=8))
            parent(_cyl("RailCollar%s" % tag, (rx, hyh, 2.03), 0.026, 0.03,
                        chrome, verts=10))
            hyh += 2.0
    # hanging yellow handles on swing pivots (animated in _anim_handles:
    # they swing with the braking, settle, then swing again on departure)
    # handles staggered 0.5 m from the stanchion poles (poles at y0+1, y0+3,
    # ...): the old y0+0.9 start put grips within 11 cm of a pole and the torus
    # (r 0.085) intersected the pole (r 0.025)
    hy = y0 + 1.5
    hi = 0
    while hy < y1 - 0.6:
        for rx in (-1.0, -2.2):
            piv = bpy.data.objects.new("HandlePivot%s%d" % (tag, hi), None)
            piv.location = (rx, hy, 2.02)
            bpy.context.collection.objects.link(piv)
            parent(piv)
            # Strap stops AT the ring's top (z -0.155) instead of running
            # through it, and the joint is a ROUNDED BALL rather than a
            # flat-ended bar: the old cylinder spanned z -0.21..-0.16 and so
            # protruded into the ring hole (inner edge z -0.185) -- "connection
            # ends should not protrude into the ring and are usually rounded
            # smooth ends" (user 2026-12-19). Ball at -0.165 r 0.019 spans
            # -0.184..-0.146: it overlaps the ring tube, clears the hole.
            strap = _box("Strap%s%d" % (tag, hi), (0, 0, -0.0825),
                         (0.014, 0.032, 0.145), handle_m)
            strap.parent = piv
            bpy.ops.mesh.primitive_uv_sphere_add(radius=0.019, segments=16,
                                                 ring_count=10,
                                                 location=(0, 0, -0.165))
            conn = bpy.context.active_object
            conn.name = "StrapConn%s%d" % (tag, hi)
            conn.data.materials.append(chrome)
            conn.parent = piv
            bpy.ops.mesh.primitive_torus_add(location=(0, 0, 0),
                                             rotation=(0, math.radians(90), 0),
                                             major_radius=0.07, minor_radius=0.015)
            t = bpy.context.active_object
            t.name = "Handle%s%d" % (tag, hi)
            t.location = (0, 0, -0.24)
            t.data.materials.append(handle_m)
            t.parent = piv
        hy += 1.0
        hi += 1


def _build_led_strips(tag, y0, y1, parent):
    """Continuous LED ceiling strips (emissive) + area lights beneath,
    returned for flicker animation via the material/lights named below."""
    led = make_emission_mat("LEDStrip" + tag, (0.85, 0.92, 1.0), 20.0)
    for rx in (-0.85, -2.35):
        parent(_box("LEDStripMesh" + tag, (rx, (y0 + y1) / 2, 2.20),
                    (0.12, y1 - y0 - 0.6, 0.04), led))
        # 160 W rectangle strips: bright, evenly lit carriage (reference look)
        parent(_area_light("LEDLight" + tag, (rx, (y0 + y1) / 2, 2.16), 160,
                           (0.85, 0.92, 1.0), size=y1 - y0 - 0.6, size_y=0.16))


def _build_car_details(tag, y0, y1, wall_m, dark, parent):
    """Floor/ceiling/wall trim: coving, panel seams, vents, speaker domes."""
    cy = (y0 + y1) / 2
    length = y1 - y0
    # coving strips where floor/ceiling meet each wall -- 45-degree chamfers,
    # because sharp interior corners are a safety hazard (user, 2026-12-19)
    parent(_box("CoveN" + tag, (IN_WALL_NEAR - 0.03, cy, 0.05),
                (0.10, length - 0.2, 0.10), wall_m, rot=(0, math.radians(45), 0)))
    parent(_box("CoveF" + tag, (IN_WALL_FAR + 0.03, cy, 0.05),
                (0.10, length - 0.2, 0.10), wall_m, rot=(0, math.radians(45), 0)))
    parent(_box("CoveCeilN" + tag, (IN_WALL_NEAR - 0.03, cy, 2.20),
                (0.09, length - 0.2, 0.09), wall_m, rot=(0, math.radians(45), 0)))
    parent(_box("CoveCeilF" + tag, (IN_WALL_FAR + 0.03, cy, 2.20),
                (0.09, length - 0.2, 0.09), wall_m, rot=(0, math.radians(45), 0)))
    # vertical corner chamfers where end walls meet side walls (4 per car)
    ci = 0
    for cyy in (y0 + 0.10, y1 - 0.10):
        for cxw in (IN_WALL_NEAR, IN_WALL_FAR):
            parent(_box("CornerV%s%d" % (tag, ci), (cxw, cyy, 1.13),
                        (0.07, 0.07, 2.26), wall_m,
                        rot=(0, 0, math.radians(45))))
            ci += 1
    # transverse floor + ceiling panel seams
    y = y0 + 0.75
    i = 0
    while y < y1 - 0.5:
        parent(_box("FloorSeam%s%d" % (tag, i), (-1.6, y, 0.041),
                    (2.3, 0.015, 0.003), dark))
        parent(_box("CeilSeam%s%d" % (tag, i), (-1.6, y, 2.221),
                    (2.3, 0.02, 0.008), dark))
        y += 1.5
        i += 1
    # ceiling vents + speaker domes
    for vy in (y0 + 2.5, y1 - 2.5):
        parent(_box("Vent%s" % tag, (-1.6, vy, 2.216), (0.5, 0.3, 0.018), dark))
    for sy in (y0 + 4.0, cy, y1 - 4.0):
        parent(_cyl("Speaker%s" % tag, (-1.6, sy, 2.212), 0.07, 0.03, dark,
                    verts=12))


def build_camera():
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 24
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 4.0
    cam_data.dof.focus_distance = 8.0
    cam = bpy.data.objects.new("Cam", cam_data)
    cam.location = (2.0, -24.0, 1.65)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    return cam


# ----------------------------------------------------------- animation -----
# Beat sheet (24 fps, 1530 frames = 64 s):
#   1   1-90    stand on platform, nervous glances over shoulders
#   2  73-456   train arrives from the -Y tunnel, brakes to a full stop
#   3 457-528   final look down the empty platform (EXIT sign glowing)
#   4 529-600   hurry to the tail-car door; doors open
#   5 601-696   step into the tail car; glance back as the doors close
#   6 697-1417  the long walk tail->cab; the train LURCHES into motion ~1/3 in
#               (f950) and the lights die car by car around the viewer
#   7 1417-1530 reach the cab car (1/4 in, crew partition ahead), turn and look
#               back: the wraith's eyes kindle 75 m off in the tail car; hold
B_CAM_XY = (1.6, -45.0)           # camera start (south end, by car 1)
B_TRAIN_Y0 = -120.0               # TrainRoot y at frame 1. The nose (root+46)
                                  # starts 10 m INSIDE the -Y tunnel and clears
                                  # the tunnel mouth (-64) at ~f28 -- right at
                                  # the f24 shoulder-glance, so the train reads
                                  # as already ENTERING the station rather than
                                  # starting to move when the viewer looks (user
                                  # 2026-12-19).
B_ARRIVE = (73, 456)              # headlights emerge -> full stop
B_DOORS_OPEN, B_DOORS_CLOSE = (568, 598), (660, 690)
B_DEPART = (950, 1530)            # the LURCH: train starts moving ~1/3 into the
                                  # walk and never stops -- runs to FRAME_END
B_FLICKER = (1000, 1350)          # light-death cascade rolls through during walk
B_WRAITH_APPEAR = 1484            # eyes kindle in the tail car as viewer turns
B_WALK = (529, 1430)              # walking envelope for the gait shake


def _depart_offset(f):
    """Root-y offset of the departure run at frame f (0 before B_DEPART[0]).
    Shared by the train keys and the camera so the camera rides WITH the
    train instead of being left standing on the platform."""
    if f <= B_DEPART[0]:
        return 0.0
    dt = 1.0 / FPS
    v = y = 0.0
    ff = float(B_DEPART[0])
    while ff < f:
        v = min(v + 0.85 * dt, 9.0)
        y += v * dt
        ff += 1.0
    return y


def _anim_train(root):
    """Arrival: launch from the -Y tunnel, cruise, then BRAKE to a full stop
    inside B_ARRIVE (the old two-key ease made the train teleport to a halt).
    Departure: ease away under power across B_DEPART. The motion profile is
    integrated at 4-frame steps and keyframed LINEAR so the deceleration and
    the pull-out both read on camera."""
    # The train is ALREADY RUNNING IN at frame 1: it came out of the tunnel
    # under power before the shot opens, so it starts at cruise speed instead of
    # crawling from rest. The old v=0 start made it "start moving as soon as you
    # look over your shoulder" (user 2026-12-19); now the nose is 10 m inside
    # the -Y tunnel at f1 and clears the tunnel mouth at ~f29, right on the f24
    # shoulder-glance, so it reads as already ENTERING the station.
    v_cruise, v_brake = 8.86, 1.35          # m/s, m/s^2 (~32 km/h approach)
    dt = 4.0 / FPS
    # The loop brakes with a LEFT-ENDPOINT sum (v is reduced BEFORE the
    # y += v*dt), so the discrete braking distance is v^2/(2a) - v*dt/2: it
    # UNDERSHOOTS the continuous v^2/(2a) by v*dt/2 (0.74 m here). Pulling the
    # braking point in by exactly that lands the stop on the platform instead of
    # freezing the train 0.74 m short -- which would also leave the boarding
    # door misaligned with the platform edge the camera walks through.
    brake_start = -(v_cruise * v_cruise / (2 * v_brake) - v_cruise * dt / 2)
    y, v, f = B_TRAIN_Y0, v_cruise, 1.0
    pts = [(1.0, B_TRAIN_Y0)]
    while y < -0.002 and f <= B_ARRIVE[1]:
        if y >= brake_start:          # brake once the braking point is REACHED
            v = max(v - v_brake * dt, 0.0)
        y += v * dt
        f += 4.0
        pts.append((f, min(y, 0.0)))
    # hold at the platform through the interior beats: the loop's last point
    # is already ~0 at the natural stop, so no extra key (that spiked the
    # curve and made the train creep 0.2 m during the walk beats)
    pts.append((float(B_DEPART[0]), 0.0))
    # departure: ease away under power, v capped at 9 m/s within the shot
    v = 0.0
    y = 0.0
    f = float(B_DEPART[0])
    while f < FRAME_END:
        v = min(v + 0.85 * dt, 9.0)
        y += v * dt
        f += 4.0
        pts.append((f, y))
    pts.append((float(FRAME_END), y))
    for (pf, py) in pts:
        root.location = (0.0, py, 0.0)
        root.keyframe_insert("location", index=1, frame=int(round(pf)))
    for fc in iter_fcurves(root):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


    pass


def _anim_doors():
    """Sliding door panels: FLUSH at rest, step OUT PROUD, slide sideways, then
    go back in and sit flush again (user 2026-12-19).

    Only the car-1 centre doorway on the PLATFORM side animates. The far-side
    doors and every other car's doors stay shut for the ride.

    Panels are built at x=-0.18 (flush inside the skin, outer face on
    TRAIN_FACE_X). Sliding while flush would cut them through the wall slabs,
    so they step out to PROUD_X first and back in after closing."""
    PROUD_X = -0.115        # clear of the body face, sliding over it
    FLUSH_X = -0.18         # inside the skin, outer face flush at -0.15
    TRAVEL = 0.76
    POP = 6                 # frames to step out / back in
    for tag in ("1C",):
        for side, sgn in (("L", -1), ("R", 1)):
            ob = bpy.data.objects.get("DoorPanel%s%s" % (tag, side))
            if ob is None:
                continue
            base_y = ob.location.y
            ob.location.x = FLUSH_X
            ob.location.y = base_y
            ob.keyframe_insert("location", index=0, frame=1)
            ob.keyframe_insert("location", index=1, frame=1)
            ob.keyframe_insert("location", index=0, frame=B_DOORS_OPEN[0])
            ob.keyframe_insert("location", index=1, frame=B_DOORS_OPEN[0])
            # 1. step out proud
            ob.location.x = PROUD_X
            ob.keyframe_insert("location", index=0, frame=B_DOORS_OPEN[0] + POP)
            # 2. slide sideways open
            ob.location.y = base_y + sgn * TRAVEL
            ob.keyframe_insert("location", index=1, frame=B_DOORS_OPEN[1])
            # HOLD proud for the whole open period. Without these X keys Blender
            # interpolates the step-BACK across the entire open span, so the
            # panel drifts from -0.115 toward -0.18 while it is open and slides
            # shut -- measured -0.122 at f598 and -0.169 at f660 -- and a
            # nearly-flush panel travelling through the wall slabs clips straight
            # through them (the bug the proud offset was introduced to fix).
            ob.keyframe_insert("location", index=0, frame=B_DOORS_OPEN[1])
            ob.keyframe_insert("location", index=1, frame=B_DOORS_CLOSE[0])
            # 3. slide shut
            ob.location.y = base_y
            ob.keyframe_insert("location", index=1, frame=B_DOORS_CLOSE[0] + 8)
            # 4. back in, flush with the body -- only once it has stopped moving
            ob.keyframe_insert("location", index=0, frame=B_DOORS_CLOSE[0] + 8)
            ob.location.x = FLUSH_X
            ob.keyframe_insert("location", index=0, frame=B_DOORS_CLOSE[1])
            ob.keyframe_insert("location", index=0, frame=FRAME_END)
            ob.keyframe_insert("location", index=1, frame=FRAME_END)


def _anim_flicker():
    """Keyframe LED strip emission + area lights + board with a noisy
    on/off pattern during the reveal beat; one platform fixture flickers
    subtly throughout."""
    import random as _rnd
    rng = _rnd.Random(11)
    # --- platform fixtures that flicker throughout: deep, visible horror
    #     flicker (the old +-14% on a single fixture read as "no flicker at
    #     all" in review). FluoFlicker (fy=6) plus two other lit fixtures, each
    #     on its own seed so they don't pulse in lockstep.
    on_fluos = sorted(lt.name for lt in bpy.data.lights
                      if lt.name.startswith("Fluo") and lt.energy >= 399
                      and lt.name != "FluoFlicker")
    flick_names = ["FluoFlicker"]
    if len(on_fluos) >= 5:
        flick_names += [on_fluos[1], on_fluos[4]]
    # the FluoFlicker tube gets its own emission material so the visible tube
    # flickers in sync with its light ("TubeOnF", build_lighting_and_props)
    flick_mat_names = {"TubeOnF"}

    def flick_series(seed, p_drop, p_dip, n):
        fr = _rnd.Random(seed)
        out = []
        for _ in range(n):
            r = fr.random()
            if r < p_drop:
                out.append(0.05)                       # hard dropout
            elif r < p_drop + p_dip:
                out.append(0.35 + 0.5 * fr.random())   # sickly dip
            else:
                out.append(1.0)
        return out

    n_fl = FRAME_END // 3 + 1
    series = {nm: flick_series(21 + 17 * i, 0.05, 0.16, n_fl)
              for i, nm in enumerate(flick_names)}
    # hold everything at FULL brightness until the flicker beat, EXCEPT the
    # throughout-flickering fixtures (keyed from frame 1 below): without the
    # hold keys the f-curves hold the first flicker sample for the whole
    # pre-flicker sequence -- the interior rendered near-black before
    for lt in bpy.data.lights:
        if (lt.name.startswith(("LEDLight", "Fluo"))
                and lt.name not in flick_names):
            lt.keyframe_insert("energy", frame=1)
            lt.keyframe_insert("energy", frame=B_FLICKER[0] - 1)
    for m in bpy.data.materials:
        if (m.name.startswith(("LEDStrip", "MetroLED", "TubeOn", "RouteMap"))
                and m.node_tree and m.name not in flick_mat_names):
            for n in m.node_tree.nodes:
                if n.type == "EMISSION":
                    n.inputs["Strength"].keyframe_insert(
                        "default_value", frame=1)
                    n.inputs["Strength"].keyframe_insert(
                        "default_value", frame=B_FLICKER[0] - 1)
    flicker_objs = []
    for o in bpy.data.objects:
        if o.name.startswith(("LEDLight", "BoardLight")):
            flicker_objs.append(o)
        elif o.type == "MESH" and o.data.materials:
            m = o.data.materials[0]
            if m and m.name.startswith(("LEDStrip", "MetroLED", "RouteMap")):
                flicker_objs.append(o)
    # emission strength lives on the material node; lights on the light data.
    # Each entry is tagged with its car number (trailing digit) so the death
    # cascade can kill the cars one at a time.
    def car_of(name):
        for ch in reversed(name):
            if ch.isdigit():
                return int(ch)
        return 0

    mats = {}
    for o in flicker_objs:
        if o.type == "LIGHT":
            mats[o.data.name] = (o.data, "energy", o.data.energy,
                                 car_of(o.data.name))
        elif o.type == "MESH":
            for m in o.data.materials:
                if m.name.startswith(("LEDStrip", "MetroLED", "RouteMap")) and m.node_tree:
                    for n in m.node_tree.nodes:
                        if n.type == "EMISSION":
                            mats[m.name + n.name] = (n.inputs["Strength"],
                                                     "default_value",
                                                     n.inputs["Strength"].default_value,
                                                     car_of(m.name))
    # --- platform flicker: apply the precomputed series to each fixture's
    #     light, and to the FluoFlicker tube's emission material in sync ---
    for nm in flick_names:
        lt = bpy.data.lights.get(nm)
        if not lt:
            continue
        base_e = lt.energy
        for i, f in enumerate(range(1, FRAME_END + 1, 3)):
            lt.energy = base_e * series[nm][i]
            lt.keyframe_insert("energy", frame=f)
    tf = bpy.data.materials.get("TubeOnF")
    if tf and tf.node_tree:
        for n in tf.node_tree.nodes:
            if n.type == "EMISSION":
                base = n.inputs["Strength"].default_value
                for i, f in enumerate(range(1, FRAME_END + 1, 3)):
                    n.inputs["Strength"].default_value = \
                        base * series["FluoFlicker"][i]
                    n.inputs["Strength"].keyframe_insert(
                        "default_value", frame=f)
    # --- light-death cascade: the station reacts to the wraith ---
    # car 5's strips die first with angry dropouts, then 4, then 3; cars 1-2
    # sag to embers out of sight. Platform fixtures, the departure board and
    # the destination display stay lit -- they read through the windows as
    # the train pulls out.
    def setv(target, attr, v, f):
        if attr == "energy":
            target.energy = v
            target.keyframe_insert("energy", frame=f)
        else:
            target.default_value = v
            target.keyframe_insert("default_value", frame=f)

    death = {5: (B_FLICKER[0], B_FLICKER[0] + 42),
             4: (B_FLICKER[0] + 30, B_FLICKER[0] + 76),
             3: (B_FLICKER[0] + 62, B_FLICKER[0] + 100),
             2: (B_FLICKER[0] + 72, B_FLICKER[1]),
             1: (B_FLICKER[0] + 80, B_FLICKER[1])}
    # true-kill embers: 0.015 read as "still on" against a dark car (the
    # f1850 spot-check showed white strips during the pull-out)
    end_v = {5: 0.002, 4: 0.004, 3: 0.006, 2: 0.03, 1: 0.02}
    # --- ride-long stutter: occasional dips BEFORE the death cascade so the
    #     carriage never looks "too stable" (user: no flicker visible in the
    #     train). Deterministic per car so each car's strip material AND area
    #     light dip together; staggered so the stutter follows the camera as
    #     it walks tail->cab.
    car_events = {}
    for car in range(1, 6):
        crng = _rnd.Random(100 + car)
        evs = []
        f = 130 + car * 41
        while f < B_FLICKER[0] - 8:
            if crng.random() < 0.62:
                evs.append((f, 0.30 + 0.35 * crng.random(),
                            0.75 + 0.25 * crng.random()))
            f += 85 + int(crng.random() * 130)
        car_events[car] = evs
    for key, (target, attr, base, car) in mats.items():
        if car == 0:
            continue
        for (f, dip, rec) in car_events.get(car, ()):
            setv(target, attr, base, f - 1)
            setv(target, attr, base * dip, f)
            setv(target, attr, base * rec, f + 2)
            setv(target, attr, base, f + 4)
    for key, (target, attr, base, car) in mats.items():
        if car == 0:
            continue                     # board + untagged: hold lit
        f0, f1 = death[car]
        span = float(max(f1 - f0, 1))
        for f in range(f0, f1 + 1, 2):
            prog = (f - f0) / span
            v = (1.0 - prog) ** 1.5 * (0.4 + 0.6 * rng.random())
            if rng.random() < 0.35 * (1.0 - prog):
                v *= 0.07                # hard dropout stutters
            setv(target, attr, base * v, f)
        setv(target, attr, base * end_v[car], f1)
        setv(target, attr, base * end_v[car], FRAME_END)

    # --- the abandoned phone (car-2 seat): the screen wakes as a NOTIFICATION
    #     exactly as the camera comes level with it (~f862), double-blinking for
    #     the two audio pings (PHONE_F=860/874 in audio_build.py), then dies for
    #     good as the camera passes.  Retimed 2026-12-18 from the old
    #     1046/1052/1058 "gutter-out" keys, which fired ~8 s AFTER the camera
    #     had already passed the phone (camera is at y~-2.5 by f1046, phone at
    #     y=-20.3), so the old beat was never even on screen.
    ph = bpy.data.materials.get("PhoneScreen")
    if ph and ph.node_tree:
        for n in ph.node_tree.nodes:
            if n.type == "EMISSION":
                for f, v in ((1, 0.0), (830, 0.0), (848, 0.5), (860, 3.2),
                             (867, 1.2), (874, 2.4), (890, 0.0)):
                    n.inputs["Strength"].default_value = v
                    n.inputs["Strength"].keyframe_insert("default_value", frame=f)
    pg = bpy.data.lights.get("PhoneGlow")
    if pg:
        for f, v in ((1, 0.0), (830, 0.0), (848, 0.05), (860, 0.22),
                     (867, 0.08), (874, 0.15), (890, 0.0)):
            pg.energy = v
            pg.keyframe_insert("energy", frame=f)
    # --- the platform clock glitches through the early beats
    clk = bpy.data.materials.get("ClockGlow")
    if clk and clk.node_tree:
        for n in clk.node_tree.nodes:
            if n.type == "EMISSION":
                base = n.inputs["Strength"].default_value
                for f in range(1, B_ARRIVE[1], 3):
                    v = base * (0.10 if rng.random() < 0.09 else 1.0)
                    n.inputs["Strength"].default_value = v
                    n.inputs["Strength"].keyframe_insert("default_value", frame=f)


def _anim_silhouettes():
    """One wraith, one reveal: hidden until B_WRAITH_APPEAR -- the eyes
    kindle at the far end of car 5 (~75 m away) while the camera holds in
    car 1, staring down the gangway tunnel the whole way."""
    def const_hide(ob):
        for fc in iter_fcurves(ob):
            if fc.data_path == "hide_render":
                for kp in fc.keyframe_points:
                    kp.interpolation = "CONSTANT"

    for o in [x for x in bpy.data.objects
              if x.name.startswith("SilhouetteTrain")]:
        o.hide_render = True
        o.keyframe_insert("hide_render", frame=1)
        o.hide_render = False
        o.keyframe_insert("hide_render", frame=B_WRAITH_APPEAR)
        if o.animation_data is not None:
            const_hide(o)


def _bake_camera_shake(cam):
    """Replace the sparse waypoint keys with dense per-frame keys: smooth base
    path plus procedural handheld shake -- gait-synced vertical bob and lateral
    sway driven by the path's own speed (stride ~0.72 m), footfall dips,
    breathing when idle, smoothed tremor, and turn stabilization (the head
    steadies while the body whips around). Deterministic: fixed seeds."""
    import random as _rnd
    rng = _rnd.Random(777)
    n = FRAME_END
    comps = {}
    for fc in iter_fcurves(cam):
        if fc.data_path in ("location", "rotation_euler"):
            comps.setdefault(fc.data_path, {})[fc.array_index] = fc
    base = {}
    for path in comps:
        for i, fc in comps[path].items():
            base[(path, i)] = [fc.evaluate(f) for f in range(1, n + 1)]
    lx, ly = base[("location", 0)], base[("location", 1)]
    rz = base[("rotation_euler", 2)]
    # speed (m/s) and yaw rate (deg/s) from central differences
    spd = [0.0] * n
    for f in range(n):
        a, b = max(f - 1, 0), min(f + 1, n - 1)
        spd[f] = (math.hypot(lx[b] - lx[a], ly[b] - ly[a])
                  / max((b - a) / FPS, 1e-6))
    yawr = [0.0] * n
    for f in range(n):
        a, b = max(f - 2, 0), min(f + 2, n - 1)
        yawr[f] = (abs(rz[b] - rz[a]) * 180.0 / math.pi
                   / max((b - a) / FPS, 1e-6))
    # gait blend: smoothstep of speed, then ~0.5 s moving-average smoothing
    gb = []
    for f in range(n):
        t = min(max((spd[f] - 0.12) / 0.45, 0.0), 1.0)
        gb.append(t * t * (3 - 2 * t))
    for _ in range(6):
        gb = [sum(gb[max(i - 3, 0):i + 4]) / len(gb[max(i - 3, 0):i + 4])
              for i in range(n)]
    # gait ONLY while actually walking (B_WALK): the departure run is fast in
    # world space but the camera is STANDING inside the train -- no head-bob
    # there, just structural rumble (below)
    def walk_env(fr):
        a, b = B_WALK
        lo, hi = a - 24, b + 24
        if not (lo <= fr <= hi):
            return 0.0
        t = min((fr - lo) / 24.0, (hi - fr) / 24.0, 1.0)
        return t * t * (3 - 2 * t)
    gb = [gb[f] * walk_env(f + 1) for f in range(n)]
    # step phase: cadence follows speed (stride ~0.72 m), capped at 2.1 Hz
    phase = [0.0] * n
    ph = 0.0
    for f in range(n):
        ph += 2 * math.pi * min(max(spd[f] / 0.72, 0.0), 2.1) / FPS
        phase[f] = ph

    def tremor(amp):
        raw = [rng.gauss(0.0, 1.0) for _ in range(n + 4)]
        return [sum(raw[f:f + 5]) / 5.0 * amp for f in range(n)]

    tx, ty, tz = tremor(0.0035), tremor(0.0035), tremor(0.0035)
    rxn, ryn, rzn = tremor(0.0022), tremor(0.0022), tremor(0.0022)
    # turn stabilization: shake fades to ~0.3x while the head whips around
    stab = [0.30 + 0.70 / (1.0 + (yawr[f] / 55.0) ** 2) for f in range(n)]
    # structural rumble: faint while the train roars past (arrival), building
    # to a strong ride-out vibration while the train pulls out (departure)
    rum = [0.0] * n
    for f in range(n):
        fr = f + 1
        if B_ARRIVE[0] - 30 <= fr <= B_ARRIVE[1]:
            tt = (fr - B_ARRIVE[0] + 30) / float(FPS)
            rum[f] = (0.4 * min(tt / 4.0, 1.0)
                      * min((B_ARRIVE[1] + 30 - fr) / (3.0 * FPS), 1.0))
        elif fr >= B_DEPART[0]:
            tt = (fr - B_DEPART[0]) / float(FPS)
            v_tr = min(0.85 * tt, 9.0)
            rum[f] = min(tt / 1.5, 1.0) * (0.35 + 0.65 * v_tr / 9.0)

    # tremor is HANDHELD shake and belongs to a camera that is MOVING. While the
    # viewer stands still -- watching the train come to a stop -- a constant
    # tremor reads as the TRAIN itself vibrating (user 2026-12-19: "why does
    # train shakes after it stops", "fix the stationary train shake"). TrainRoot
    # is provably frozen across the stop (measured 0.00000 m/frame, 0 direction
    # reversals), so every pixel of wobble on those frames is this camera term.
    # Scaled by the gait blend: a standing viewer is steady, a walking one keeps
    # the handheld feel.
    still = [0.12 + 0.88 * gb[f] for f in range(n)]

    for path in comps:
        for i, fc in comps[path].items():
            vals = base[(path, i)]
            out = []
            for f in range(n):
                t = (f + 1) / float(FPS)
                g = gb[f]
                s = stab[f] * still[f]
                phs = phase[f]
                yaw = rz[f]
                wx, wyaw = abs(math.cos(yaw)), abs(math.sin(yaw))
                v = vals[f]
                if path == "location":
                    if i == 2:   # z: bob + footfall dip + breathing + tremor
                        v += ((0.024 * math.sin(phs)
                               + 0.007 * math.sin(2 * phs + 0.9)) * g
                              - 0.005 * max(0.0, math.cos(phs)) ** 8 * g
                              + 0.005 * math.sin(2 * math.pi * 0.24 * t) * (1 - g)
                              + tz[f] * s)
                    elif i == 0:  # x: lateral sway + fore-aft micro + tremor
                        v += (0.012 * math.cos(phs) * g * wx
                              + 0.006 * math.sin(2 * phs) * g * wyaw + tx[f] * s)
                    else:         # y: same, heading-weighted the other way
                        v += (0.012 * math.cos(phs) * g * wyaw
                              + 0.006 * math.sin(2 * phs) * g * wx + ty[f] * s)
                else:
                    if i == 1:   # roll-ish: gait wobble + tremor
                        v += 0.004 * math.sin(phs + 0.6) * g + ryn[f] * s
                    else:
                        v += (rxn[f] if i == 0 else rzn[f]) * s
                r = rum[f]
                if r > 0.0 and path == "location":
                    if i == 2:
                        v += r * (0.0045 * math.sin(2 * math.pi * 6.3 * t
                                                      + 1.1)
                                  + 0.0028 * math.sin(2 * math.pi * 9.7 * t
                                                      + 0.3))
                    elif i == 0:
                        v += r * 0.0022 * math.sin(2 * math.pi * 5.1 * t + 0.7)
                    else:
                        v += r * 0.0018 * math.sin(2 * math.pi * 4.3 * t + 2.0)
                elif r > 0.0:
                    v += r * 0.0012 * math.sin(2 * math.pi * 7.9 * t + 0.5)
                out.append(v)
            while len(fc.keyframe_points):
                fc.keyframe_points.remove(fc.keyframe_points[-1], fast=True)
            fc.keyframe_points.add(n)
            for j in range(n):
                kp = fc.keyframe_points[j]
                kp.co = (j + 1, out[j])
                kp.interpolation = "LINEAR"
            fc.update()


def _anim_camera(cam):
    """POV path: glances, the arrival, boarding car 1, a few steps in, the
    long-shot reveal down the train, and the ride out. Head-bob only while
    walking (platform hurry + the step into car 1)."""
    x0, y0 = B_CAM_XY
    # (frame, x, y, z, yaw_deg, pitch_deg)  yaw 0 = +Y, +yaw turns toward -X
    path = [
        # beat 1: standing at the south end, nervous glances
        (1,   x0, y0, 1.65,   8,  -2),
        (24,  x0, y0, 1.64,  38,  -1),   # over the left shoulder (track side)
        (44,  x0, y0, 1.65,  -6,  -2),
        (62,  x0, y0, 1.64, -34,  -1),   # right (back wall, vending machine)
        (84,  x0, y0, 1.65,   4,  -2),
        # beat 2: arrival -- headlights resolve in the -Y tunnel darkness
        (100, x0, y0, 1.65,  95,  -3),   # snap-look toward the tunnel
        (130, x0, y0, 1.65, 155,  -4),   # lights grow; rumble builds
        (170, x0, y0, 1.65, 168,  -3),   # nose sweeps past on the left
        (230, x0, y0, 1.65, 105,  -2),   # cars streaming past
        (300, x0, y0, 1.65,  92,  -2),
        (370, x0, y0, 1.65,  96,  -2),   # braking; the whole train easing down
        (420, x0, y0, 1.65, 100,  -2),
        (445, x0, y0, 1.65, 104,  -1),   # stopped; tail lights alongside
        (456, x0, y0, 1.65, 100,  -1),
        # beat 3: final look down the empty platform (+Y) -- EXIT sign glowing
        (475, x0, y0, 1.65,  40,  -1),
        (500, x0, y0, 1.65,   8,  -1),
        (528, x0, y0, 1.65,   2,  -1),
        # beat 4: hurry to the car-1 boarding door (y=-37). The camera starts
        # at y0=-45, so the door is +Y (NORTH) -- the old waypoints subtracted
        # (y0-2.6 ... y0-6.9 = -47.6..-51.9), walking SOUTH away from the door
        # and then JUMPING 14.5 m north to -37.4 in 16 frames (~23 m/s): the
        # "flying into the train" the user called out (2026-12-19). Now an even
        # ~1.3 m stride per 12 frames (~2.5 m/s hurry) straight at the door,
        # yaw easing toward the train as it is approached.
        (540, 1.52, y0 + 1.3, 1.63,  12,  -2),
        (552, 1.44, y0 + 2.6, 1.61,  24,  -3),
        (564, 1.34, y0 + 3.9, 1.62,  38,  -3),
        (576, 1.22, y0 + 5.1, 1.63,  52,  -2),
        (588, 1.05, y0 + 6.4, 1.62,  64,  -2),
        (600, 0.85, -37.4, 1.62,  74,  -2),   # at the door, doors opening
        # beat 5: step through into car 1, face down the train
        (615, 0.30, -37.2, 1.62,  78,  -2),
        (632, -0.70, -37.0, 1.61,  60,  -2),  # crossing the gap
        (650, AISLE_X, -36.6, 1.63,  20,  -2),
        (662, AISLE_X, -36.3, 1.64,   0,  -2),  # facing +Y down the aisle
        (672, AISLE_X, -36.3, 1.64, 140,  -1),  # glance back: doors closing
        (688, AISLE_X, -36.3, 1.64,   0,  -2),
    ]
    # beat 6: the long walk -- tail car to cab car, ~69 m at ~2.3 m/s. Sampled
    # every 4 frames in TRAIN-LOCAL y and offset by the train's own departure
    # curve from B_DEPART[0], so the viewer RIDES the moving train instead of
    # drifting relative to the cars between sparse waypoints.
    WALK_F0, WALK_F1 = 697, 1417
    WALK_Y0, WALK_Y1 = -36.3, 32.5      # 32.5 = 1/4 into the cab car
    for f in range(WALK_F0, WALK_F1 + 1, 4):
        t = (f - WALK_F0) / float(WALK_F1 - WALK_F0)
        ly = WALK_Y0 + (WALK_Y1 - WALK_Y0) * t
        path.append((f, AISLE_X, ly + _depart_offset(f), 1.64, 0, -2))
    # beat 7: settle at the cab car, then turn and look back down the train
    path.append((1432, AISLE_X, WALK_Y1 + _depart_offset(1432), 1.64, 0, -1))
    path.append((1450, AISLE_X, WALK_Y1 + _depart_offset(1450), 1.63, 0, -1))
    path.append((1466, AISLE_X, WALK_Y1 + _depart_offset(1466), 1.64, 95, 0))
    path.append((1482, AISLE_X, WALK_Y1 + _depart_offset(1482), 1.64, 179, 1))
    path.append((FRAME_END, AISLE_X, WALK_Y1 + _depart_offset(FRAME_END), 1.64, 180, 1))
    for (f, px, py, pz, yaw, pitch) in path:
        cam.location = (px, py, 1.64)  # pz ignored: procedural shake owns height
        # camera looks down -Z by default: X=90deg levels it to the horizon;
        # +yaw turns toward -X (track side), so the path's yaw signs hold
        cam.rotation_euler = Euler((math.radians(90.0 + pitch), 0.0,
                                    math.radians(yaw)), "XYZ")
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)
    for fc in iter_fcurves(cam):
        if fc.data_path in ("location", "rotation_euler"):
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = kp.handle_right_type = "AUTO_CLAMPED"
    # replace the sparse waypoint keys with dense per-frame keys carrying the
    # procedural handheld shake (see _bake_camera_shake)
    _bake_camera_shake(cam)


def _anim_handles():
    """Hanging handles swing whenever the train is MOVING.

    Two components, each a damped sine with its own per-handle phase jitter so
    a row of handles never moves as one:

      * LURCH -- the transient thrown by braking into the station and by the
        departure lurch. This was the only behaviour before.
      * SWAY -- a slower, longer-lived swing that persists while the train is
        under way, so the handles never look frozen once the lurch decays
        (user 2026-12-19: "add some swinging to the handle grabs when train
        moves to add to the immersion"). The old single-component decay of
        exp(-t/3.2) left them dead still within ~10 s of every beat, which is
        why the carriage read as static during the whole ride-out.

    Amplitudes are RADIANS about the pivot. The grip hangs 0.24 m below it, so
    0.1 rad is roughly a 2.4 cm swing at the ring -- visible but not silly.
    Handles are parented to TrainRoot, so they also carry the train's own
    motion; this is the swing RELATIVE to that."""
    import random as _rnd
    rng = _rnd.Random(31)
    # (start, end, lurch_amp, lurch_freq, sway_amp, sway_freq)
    WINDOWS = (
        # braking into the station
        (300, B_ARRIVE[1] + 30, 0.075, 1.15, 0.030, 0.55),
        # the departure lurch, then the train runs to the end of the film
        (B_DEPART[0], FRAME_END, 0.20, 0.95, 0.085, 0.62),
    )
    for ob in bpy.data.objects:
        if not ob.name.startswith("HandlePivot"):
            continue
        phi = rng.uniform(0.0, 2.0 * math.pi)
        phi2 = rng.uniform(0.0, 2.0 * math.pi)
        ob.rotation_euler = (0.0, 0.0, 0.0)
        ob.keyframe_insert("rotation_euler", index=0, frame=1)
        for (f0, f1, lamp, lfreq, samp, sfreq) in WINDOWS:
            for f in range(f0, f1 + 1, 3):
                tt = (f - f0) / float(FPS)
                # lurch decays over ~3.2 s; sway decays much slower (~14 s) so
                # motion persists across the whole ride-out
                th = (lamp * math.exp(-tt / 3.2) * math.sin(
                    2 * math.pi * lfreq * tt + phi)
                    + samp * math.exp(-tt / 14.0) * math.sin(
                        2 * math.pi * sfreq * tt + phi2))
                ob.rotation_euler = (th, 0.0, 0.0)
                ob.keyframe_insert("rotation_euler", index=0, frame=f)
        ob.rotation_euler = (0.0, 0.0, 0.0)
        ob.keyframe_insert("rotation_euler", index=0, frame=FRAME_END)


def animate():
    root = bpy.data.objects.get("TrainRoot")
    cam = bpy.data.objects.get("Cam")
    if root:
        _anim_train(root)
    _anim_doors()
    _anim_flicker()
    _anim_silhouettes()
    _anim_handles()
    if cam:
        _anim_camera(cam)


def build_scene():
    _wipe_scene()
    build_platform()
    build_lighting_and_props()
    build_led_board()
    _build_graffiti()
    _build_vending()
    _build_tunnels()
    _build_platform_dressing()
    mat_set = (
        make_train_mat(),
        make_window_glass_mat(),
        make_simple_mat("MetroDark", (0.015, 0.015, 0.015), 0.8),
        make_chrome_mat(),
        make_chartreuse_mat(),
        make_handle_mat(),
        make_seat_fabric_mat(),
        # interior floor/wall/ceiling. The previous set (tex/interior/*)
        # rendered as a brown speckled BARK-like texture -- "horrible and out
        # of place" (user 2026-12-19). Replaced with the 2k PBR drop:
        # metal ENAMEL on walls + ceiling (user: "use metal enamel pbr for the
        # internal walls and ceiling of the train") and a dark sealed concrete
        # floor. Each set carries its own colour/roughness/normal.
        # 2026-12-19: LIGHTER floor so the blood trail reads (user: "you will
        # need a lighter floor though to make these stand out"). The old
        # InteriorFloor scan MEASURED mean luma 0.323 and dark arterial red on
        # dark concrete disappears. TrainFloorLight (concrete-sidewalk) measures
        # 0.780 -- 2.4x lighter, picked by measuring ~14 candidates rather than
        # by filename, because picking "charcoal" for a dark scene already
        # caused one "seats are black" bug.
        make_image_mat("MetroInteriorFloor",
                       _tex("pbr2k/TrainFloorLight/color.jpg"),
                       _tex("pbr2k/TrainFloorLight/rough.jpg"),
                       _tex("pbr2k/TrainFloorLight/normal.jpg"), rough=0.62),
        # "Metal ENAMEL" is paint over steel, and paint is a DIELECTRIC: in PBR
        # terms that is metallic ~0 with a coloured albedo and a low roughness
        # (the sheen comes from the clear coat, not from metal reflectance).
        # Keeping metallic low is also what renders correctly here -- with no
        # IBL in the Godot scene a high metallic value goes black.
        make_image_mat("MetroInteriorWall",
                       _tex("pbr2k/InteriorEnamel/color.jpg"),
                       _tex("pbr2k/InteriorEnamel/rough.jpg"),
                       _tex("pbr2k/InteriorEnamel/normal.jpg"),
                       rough=0.30, metallic=0.05),
        make_image_mat("MetroInteriorCeil",
                       _tex("pbr2k/InteriorEnamel/color.jpg"),
                       _tex("pbr2k/InteriorEnamel/rough.jpg"),
                       _tex("pbr2k/InteriorEnamel/normal.jpg"),
                       rough=0.42, metallic=0.05),
    )
    build_train(mat_set)
    # world-scale cube-projected UVs so the tiled PBR scans keep real-world
    # size (ad panels + posters keep default cube UVs: poster stretched to fit)
    uv_project_by_mat({"MetroFloorReal"}, 2.0)
    uv_project_by_mat({"MetroPillarConc"}, 1.0)
    uv_project_by_mat({"MetroWallTrough", "MetroWallBackReal", "MetroCeilReal"}, 1.5)
    uv_project_by_mat({"MetroInteriorWall", "MetroInteriorCeil",
                       "MetroInteriorFloor"}, 1.2)
    # The train EXTERIOR is an image material now, so the body needs real UVs
    # too -- the old procedural mat read Object coordinates and was baked
    # instead, so it never had any.
    # uv_project_by_mat matches MATERIAL names, not object names. This used to
    # be passed set("TrainBody1".."TrainBody5") -- object names -- so it matched
    # NOTHING and silently left the train body on default cube UVs: one 2k scan
    # stretched once across each 18 m car (measured uv_span 1.00 where ~18 was
    # wanted). That is the smeared streaking down the train exterior. The body
    # objects carry the MetroTrain material, so that is what to match.
    uv_project_by_mat({"MetroTrain"}, 1.0)
    # The ad posters render UPSIDE DOWN (user 2026-12-19): default cube UVs put
    # V the wrong way on the panel's visible face. Flipping the mesh UVs (not a
    # Mapping node) is what survives the glTF export.
    uv_ad_panels()
    flip_uv_v(set("MetroPoster%d" % i for i in range(2)))
    uv_project_by_mat({"MetroBenchWood"}, 0.8)
    # The five materials converted from procedural to real PBR scans this pass
    # (seat fabric / concrete / ballast / pole / rail) still carried their old
    # default 0-1 cube UVs, because the procedural versions read OBJECT
    # coordinates and never needed a UV map. Left alone, each 2k scan is
    # stretched ONCE across every object however large -- on MetroRail (2
    # objects spanning the whole ~120 m trough) and MetroPole (90 poles) that
    # is severe smearing. Cube-project at world scale so 1 UV unit = `tile`
    # metres and the scan tiles at its real scanned size, same as the platform.
    # Seat fabric and the pole wrap are small-scale details, so they tile tight.
    uv_project_by_mat({"MetroSeatFabric"}, 0.45)
    uv_project_by_mat({"MetroConcrete"}, 1.0)
    uv_project_by_mat({"MetroBallast"}, 0.6)
    uv_project_by_mat({"MetroPole"}, 0.5)
    uv_project_by_mat({"MetroRail"}, 1.2)
    sil_mat = make_silhouette_mat()
    build_silhouette("SilhouetteTrain", SIL_TRAIN, sil_mat, height=1.80,
                     face=1)    # stares back down the train at the viewer
    # the wraith RIDES the train: parent every part to TrainRoot (identity at
    # build time) so the departure carries it away inside car 5
    root_ob = bpy.data.objects.get("TrainRoot")
    if root_ob is not None:
        for o in bpy.data.objects:
            if o.name.startswith("SilhouetteTrain"):
                o.parent = root_ob
    build_camera()
    _build_world()
    animate()
    sc = bpy.context.scene
    sc.render.fps = FPS
    sc.frame_start = 1
    sc.frame_end = FRAME_END
    # render defaults baked into the blend (test/render scripts may override)
    sc.render.engine = "CYCLES"
    sc.cycles.samples = 192
    sc.cycles.use_adaptive_sampling = True
    sc.cycles.adaptive_threshold = 0.01
    sc.cycles.use_denoising = True
    # This scene is dark + volumetric (fog) -- Cycles' hardest case -- and the
    # user reported heavy noise. OIDN with albedo+normal guide passes and the
    # accurate prefilter, more samples, a tighter threshold, and finer volume
    # steps are what actually clean up low-light volumetric renders.
    sc.cycles.denoiser = "OPENIMAGEDENOISE"
    sc.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    sc.cycles.denoising_prefilter = "ACCURATE"
    sc.cycles.volume_step_rate = 0.75
    sc.cycles.sample_clamp_indirect = 8.0
    sc.cycles.transmission_bounces = 8
    sc.cycles.transparent_max_bounces = 16
    sc.render.use_motion_blur = True
    sc.render.motion_blur_shutter = 0.5
    sc.render.resolution_x = 1920
    sc.render.resolution_y = 1080
    return {"objects": len(bpy.data.objects)}


if __name__ == "__main__":
    info = build_scene()
    out = os.path.join(_HERE, "metro_sequence.blend")
    bpy.ops.wm.save_as_mainfile(filepath=out)
    print("SEQ built %s -> %s" % (info, out), flush=True)
