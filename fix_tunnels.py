"""fix_tunnels.py -- replace the SOLID TunnelBox cubes (which the train and
camera punch through, causing the black frames 3094-3103) with hollow concrete
tunnel tubes + dim streaming lights, so departure/arrival read as real tunnels.

Idempotent: deletes any prior Tun* geometry/lights before rebuilding.
Modifies metro_sequence.blend (backup taken separately). 2026-12-19.
Scratch tool; deleted after use."""
import bpy
import os

SC = os.path.dirname(os.path.abspath(__file__))
BLEND = os.path.join(SC, "metro_sequence.blend")

# tunables (iterate via CPU render)
ENERGY = 14.0          # dim, eerie streaming lights
SPACING = 18.0
LIGHT_COLOR = (1.0, 0.82, 0.60)   # warm amber
LIGHT_X = -4.05        # on the left (trough) wall
LIGHT_Z = 2.7

bpy.ops.wm.open_mainfile(filepath=BLEND)

# ---- remove solid boxes + any previous tunnel build (idempotent) ----
for o in list(bpy.data.objects):
    n = o.name
    if n in ("TunnelBox0", "TunnelBox2") or n.startswith("Tun"):
        bpy.data.objects.remove(o, do_unlink=True)

# ---- tunnel structure material: dark concrete ----
mat = bpy.data.materials.get("MetroConcrete")
if mat is None:
    mat = bpy.data.materials.new("TunnelConcrete")
    mat.use_nodes = True
    b = mat.node_tree.nodes.get("Principled BSDF")
    if b:
        b.inputs["Base Color"].default_value = (0.06, 0.06, 0.065, 1.0)
        b.inputs["Roughness"].default_value = 0.95

def slab(name, x0, x1, y0, y1, z0, z1, material):
    bpy.ops.mesh.primitive_cube_add(size=2.0,
                                    location=((x0 + x1) / 2,
                                              (y0 + y1) / 2,
                                              (z0 + z1) / 2))
    o = bpy.context.active_object
    o.name = name
    o.scale = ((x1 - x0) / 2, (y1 - y0) / 2, (z1 - z0) / 2)
    bpy.ops.object.transform_apply(scale=True)
    o.data.materials.append(material)
    return o

# outer x[-4.6,0.4] z[-1.4,3.8]; hollow passage x[-4.3,0.0] z[-1.1,3.4]
# (train x[-3.05,-0.15] z[-0.3,2.3] clears with margin)
TUBES = [("Dep", 64.0, 250.0), ("Arr", -250.0, -64.0)]
for tag, ya, yb in TUBES:
    y0, y1 = min(ya, yb), max(ya, yb)
    slab("TunWallL_%s" % tag, -4.6, -4.3, y0, y1, -1.4, 3.8, mat)
    slab("TunWallR_%s" % tag, 0.0, 0.3, y0, y1, -1.4, 3.8, mat)
    slab("TunCeil_%s" % tag, -4.3, 0.0, y0, y1, 3.4, 3.8, mat)
    slab("TunFloor_%s" % tag, -4.3, 0.0, y0, y1, -1.4, -1.1, mat)

# ---- dim streaming lights down the left wall ----
n_lights = 0
for tag, ya, yb in TUBES:
    y0, y1 = min(ya, yb), max(ya, yb)
    y = y0 + 7.0
    i = 0
    while y < y1 - 5.0:
        ld = bpy.data.lights.new("TunLight_%s%d" % (tag, i), type='POINT')
        ld.energy = ENERGY
        ld.color = LIGHT_COLOR
        ld.shadow_soft_size = 0.12
        # Shadows ON (2026-12-19). With use_shadow=False the light passed
        # straight THROUGH the train body and lit the carriage interior, so the
        # tunnel washed the inside of the car instead of only reaching in through
        # the windows (user: "tunnel lights did not leak through the carriage
        # bodies but rays only came in via windows"). The body must occlude it.
        ld.use_shadow = True
        lo = bpy.data.objects.new("TunLight_%s%d" % (tag, i), ld)
        lo.location = (LIGHT_X, y, LIGHT_Z)
        bpy.context.scene.collection.objects.link(lo)
        # Mark it so the exporter can carry an explicit shadow request through to
        # Godot: the energy-threshold rule there (SHADOW_MIN_ENERGY) would
        # otherwise drop these, since 14.0 * LIGHT_GAIN(0.02) = 0.28.
        lo["force_shadow"] = True
        y += SPACING
        i += 1
        n_lights += 1

# ---- REVERTED 2026-12-19: do NOT re-add "force_shadow on exterior AREA lights".
# It was added to stop a reported light leak and MEASUREMENT DISPROVED it.
# The A/B (patch scene.json, re-render one frame, compare -- no rebuild needed)
# showed forcing shadows on all 15 exterior AREA lights moved 28.8% of pixels
# but dropped the reported wall glows by LESS than the control patches
# (left glow -0.31, right glow -2.48 vs floor control -2.84): that is global
# dimming, not leak removal, so it buys nothing and darkens the shot.
#
# What the leak actually is, each measured on frame 2300:
#  * geometry  -- a ray cast from 425 interior points found 0 holes; sealed.
#  * sun       -- there IS no sun: 58 lights are POINT 30 / AREA 25 / SPOT 3.
#  * tunnel    -- zeroing all 20 TunLight_* gave a BYTE-IDENTICAL PNG.
#  * shadows   -- cast_shadow ON/OFF: +0.00 on every patch.
#  * all lights off -- the glows stayed PIXEL-IDENTICAL (+0.00).
# => the glows are not light at all. They are EMISSIVE MATERIAL plus bloom
#    (GLOW_LEVEL in main.gd): turning bloom off dropped the patch -4.49 while
#    lights contributed exactly zero to it.

bpy.ops.wm.save_mainfile()
print("FIX_TUNNELS DONE  lights=%d  energy=%.1f  spacing=%.0f"
      % (n_lights, ENERGY, SPACING))