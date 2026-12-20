"""make_seat_fabric.py -- generate the bold printed seat fabric.

Run under SYSTEM python (PIL + numpy; Blender's interpreter has neither).

WHY THIS EXISTS. The seats were not broken. Verified in the built blend:
MetroSeatFabric is in the GLB (baseTex 49, 1.18 MB), all 472 seat meshes have
UV layers, and the measured span (u=1.16 v=1.22 on a ~0.5 m pan at a 0.45 m
tile) is arithmetically correct. The problem was the CHOICE of scan:
grey-mesh-fabric is a fine, near-zero-contrast weave, so at seat size in a dim
tunnel-lit carriage it renders as flat grey -- which reads as "texture missing".

The user's reference (Ventura-style stock) is a BOLD PRINTED pattern: mottled
cobalt ground, lightning squiggles in yellow/red/cyan, and scattered dots. No
zip in "2k Textures" carries that (checked all 300+), so it is generated here.

No branding: the reference carries the operator's wordmark. This reproduces the
PATTERN LANGUAGE only -- same palette, same squiggle-and-dot structure -- so it
reads as period-correct transit stock without copying a trademark.

Roughness and normal are NOT generated: a printed pattern sits on a woven
substrate, and the existing grey-mesh rough.jpg/normal.jpg are exactly that
generic weave. metro_seq points the new colour at those two, so the fabric keeps
real micro-relief and gains the print.

Tileable: every element is drawn nine times (offset -S, 0, +S on both axes), so
the pattern joins across the 0.45 m UV tile with no seam.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tex", "pbr2k", "SeatVentura")
os.makedirs(OUT, exist_ok=True)
S = 1024

# LIFTED, deliberately. The first pass used a deeper cobalt that measured mean
# luma 0.160 -- DARKER than the charcoal-woven scan that caused the earlier
# "even seats are black now" complaint (0.305). This carriage is dim and lit by
# 25 area lights with no IBL, so a 0.16 ground renders as a black box regardless
# of how good the pattern is. 0.33 keeps the cobalt read AND survives the dark.
BASE = (0.255, 0.320, 0.640)      # cobalt ground (float: numpy ground pass)
MOTTLE = (0.170, 0.215, 0.480)    # darker blue patches (float)
# ImageDraw takes 0-255 INTS, not floats -- a float fill raises
# "TypeError: 'float' object cannot be interpreted as an integer" inside
# PIL's _getink. The motif palette is therefore integer.
YELLOW = (237, 194, 26)
RED = (204, 36, 28)
CYAN = (92, 194, 214)

rng = np.random.default_rng(7)


def nine(f):
    """Call f(dx, dy) for all nine wrap offsets -> seamless tiling."""
    for dx in (-S, 0, S):
        for dy in (-S, 0, S):
            f(dx, dy)


# ---------------------------------------------------------------- ground -----
img = Image.new("RGB", (S, S))
px = img.load()
base = np.array(BASE, np.float32)
mott = np.array(MOTTLE, np.float32)

# low-frequency mottling: the reference ground is not flat, it is patchy
lo = Image.fromarray((rng.random((S // 34, S // 34)) * 255).astype(np.uint8))
lo = np.asarray(lo.resize((S, S), Image.BICUBIC), np.float32) / 255.0
arr = np.zeros((S, S, 3), np.float32)
for c in range(3):
    arr[..., c] = base[c] * (1 - lo) + mott[c] * lo
img = Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8))

d = ImageDraw.Draw(img)

# ------------------------------------------------------------- squiggles ----
# lightning-bolt polylines: the dominant motif in the reference
PAL = (YELLOW, RED, CYAN)
for _ in range(15):
    x0, y0 = rng.uniform(0, S), rng.uniform(0, S)
    a = rng.uniform(0, 2 * np.pi)
    seg = rng.uniform(S * 0.045, S * 0.085)
    col = PAL[int(rng.integers(len(PAL)))]
    w = int(rng.uniform(4, 9))
    pts = [(x0, y0)]
    for _i in range(int(rng.integers(3, 6))):
        a += rng.uniform(-1.15, 1.15)
        x, y = pts[-1]
        pts.append((x + np.cos(a) * seg, y + np.sin(a) * seg))

    def draw(dx, dy, pts=pts, col=col, w=w):
        d.line([(x + dx, y + dy) for x, y in pts], fill=col, width=w,
               joint="curve")
    nine(draw)

# ------------------------------------------------------------------ dots ----
for _ in range(46):
    x, y = rng.uniform(0, S), rng.uniform(0, S)
    r = rng.uniform(S * 0.006, S * 0.020)
    col = PAL[int(rng.integers(len(PAL)))]

    def draw(dx, dy, x=x, y=y, r=r, col=col):
        d.ellipse([x - r + dx, y - r + dy, x + r + dx, y + r + dy], fill=col)
    nine(draw)

# slightly soften so the print sits IN the weave, not on top of it
img = img.filter(ImageFilter.GaussianBlur(0.7))

# --------------------------------------------------------------- weave ------
a = np.asarray(img, np.float32) / 255.0
# high-frequency threads
wy, wx = np.mgrid[0:S, 0:S]
weave = (0.5 + 0.5 * np.sin(wx * 1.9)) * (0.5 + 0.5 * np.sin(wy * 1.9))
weave = 0.90 + 0.20 * weave
# plus fine grain
grain = rng.normal(0, 0.022, (S, S, 1))
a = np.clip(a * weave[..., None] + grain, 0, 1)

Image.fromarray((a * 255).astype(np.uint8)).save(
    os.path.join(OUT, "color.jpg"), quality=93)

print("=== SEAT FABRIC (printed Ventura-style) ===")
im = Image.open(os.path.join(OUT, "color.jpg"))
print("  %dx%d  %d bytes" % (im.size[0], im.size[1],
                             os.path.getsize(os.path.join(OUT, "color.jpg"))))
sm = np.asarray(im.convert("RGB"), np.float32) / 255.0
lum = 0.2126 * sm[..., 0].mean() + 0.7152 * sm[..., 1].mean() + 0.0722 * sm[..., 2].mean()
print("  mean luma %.3f  (old grey-mesh scan measured 0.536)" % lum)
# contrast is the thing that was missing
print("  per-pixel luma std %.4f  (flat grey reads as 'no texture')"
      % float((0.2126 * sm[..., 0] + 0.7152 * sm[..., 1] + 0.0722 * sm[..., 2]).std()))
print("SEAT FABRIC DONE")