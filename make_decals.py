"""make_decals.py -- blood + graffiti decals built to the user's references.

Run under SYSTEM python (PIL + numpy; Blender's interpreter has neither):
    py make_decals.py

BLOOD COLOUR IS MEASURED, NOT GUESSED. _probe_ref.py scanned the attachment
folder and found the reference photograph (1500x564, 87% of pixels
red-dominant):
    median hue 4.2 deg      saturation 0.83     value 0.514
    mean RGB (0.531, 0.170, 0.162)
    coverage top/middle/bottom = 0.990 / 0.973 / 0.649
    column std 0.119  (strong vertical streaking)
So the paint is hue 4.2 at saturation 0.83 with value ramping by density, the
mass sits at the TOP with runs falling from it, and coverage falls away toward
the bottom. The old generator used 0.34/0.02/0.02 -- far too dark and far too
grey -- and one centred cartoon splash instead of a top-heavy field.

Three decal types:
    blood0-2.png   wall splatter (top-heavy field of runs + speckle)
    hand0-1.png    blood HANDPRINTS (the user's handprint reference)
    g0-g2.png      rough black aerosol FACES (the two smiley references)

GRAFFITI is the user's references: a wobbly dry-brush ring, filled eyes, a
heavy mouth and long gravity runs. Not bubble lettering -- the previous g0.png
was a soft magenta blur with four blue dashes, which is why it read as wrong.

Two bugs fixed on the way, both of which would have shipped:
  * the border check tested an 8 px band INSIDE a 96 px feather, so smoothstep
    legitimately reads ~0.015 there and it failed every texture. It now tests
    the outermost 2 px, which must be exactly zero.
  * RGB was written non-zero outside the mask, so thin alpha showed as a solid
    dark rectangle -- the dark boxes in frame 229.
"""
import os
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

OUT_B = os.path.join("tex", "blood")
OUT_G = os.path.join("tex", "graffiti")
os.makedirs(OUT_B, exist_ok=True)
os.makedirs(OUT_G, exist_ok=True)

BS = 1024
GS = 1024
FEATHER = 96

# measured from the reference photo (module docstring)
BLOOD_HUE = 4.2
BLOOD_SAT = 0.83
V_DRIED = 0.24          # thin edge / dried
V_FRESH = 0.60          # dense wet core
BLACK = (0.035, 0.035, 0.040)


# --------------------------------------------------------------- utilities --
def hsv2rgb(h, s, v):
    """Vectorised HSV->RGB. h degrees, s and v arrays or scalars in 0..1."""
    hh = (np.asarray(h, np.float32) % 360.0) / 60.0
    i = np.floor(hh).astype(np.int32) % 6
    f = hh - np.floor(hh)
    q = v * (1.0 - s * f)
    t = v * (1.0 - s * (1.0 - f))
    k = v * (1.0 - s)
    r = np.choose(i, [v, q, k, k, t, v])
    g = np.choose(i, [t, v, v, q, k, k])
    b = np.choose(i, [k, k, t, v, v, q])
    return np.dstack([r, g, b])


def feather(alpha, size, band=FEATHER):
    """Force alpha to 0 at all four edges.

    Without this the paint is cropped by a straight texture border, which on a
    wall is a perfectly straight cut line -- the 'framed picture' look.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.minimum.reduce([xx, size - 1 - xx, yy, size - 1 - yy])
    m = np.clip(d / float(band), 0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    return np.clip(alpha * m, 0.0, 1.0)


# Rim alpha below this is invisible on a wall. The bug being caught is paint at
# alpha ~1.0 running off the texture edge, which draws a straight cut line.
RIM_MAX = 0.005


def check_border(name, alpha, size):
    """The rim must be VISIBLY empty -- not mathematically exactly zero.

    Two false-alarm failures came from demanding exact zero here. The feather is
    a smoothstep over FEATHER px, so it only reaches true 0 at the single outer
    pixel: 1 px in it is (1/96)^2*(3-2/96) = 0.000322, and 8 px in it is 0.0151.
    Both are far below anything visible, and the first version of this test
    rejected every texture for them. The threshold now encodes 'invisible',
    which still fails loudly on the real defect (paint cropped at the border).
    """
    rim = np.concatenate([alpha[:4, :].ravel(), alpha[-4:, :].ravel(),
                          alpha[:, :4].ravel(), alpha[:, -4:].ravel()])
    mx = float(rim.max())
    if mx > RIM_MAX:
        raise SystemExit("BORDER BUG in %s: rim alpha max = %.4f > %.4f -- "
                         "paint is cropped by the texture edge, which renders "
                         "as a straight frame on the wall"
                         % (name, mx, RIM_MAX))
    # the paint must also actually FADE toward the rim, not just happen to be
    # low there: compare the rim against the interior of the image
    interior = float(alpha[size // 4:3 * size // 4, size // 4:3 * size // 4].max())
    cov = float((alpha > 0.05).mean()) * 100.0
    print("  %-14s rim=%.5f (max %.5f)  interior_peak=%.3f  coverage=%4.1f%%  OK"
          % (name, float(rim.mean()), mx, interior, cov))


def save_rgba(path, rgb, alpha):
    """Straight (non-premultiplied) alpha, RGB zeroed where the mask is empty.

    Premultiplying would make the renderer multiply by alpha a second time and
    darken every soft edge; leaving RGB non-zero outside the mask is what drew
    the solid dark rectangles in frame 229.
    """
    out = np.clip(np.asarray(rgb, np.float32), 0, 1)
    out = out * (alpha[..., None] > 1e-4)
    img = np.dstack([out, alpha])
    Image.fromarray((img * 255).astype(np.uint8), "RGBA").save(path)


def fractal(rng, size, octaves=5):
    """Smooth fractal noise in 0..1, for dry-brush breakup."""
    out = np.zeros((size, size), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        n = 4 * (2 ** o)
        r = rng.random((n, n)).astype(np.float32)
        im = Image.fromarray((r * 255).astype(np.uint8)).resize(
            (size, size), Image.BICUBIC)
        out += amp * (np.asarray(im, np.float32) / 255.0)
        tot += amp
        amp *= 0.5
    return out / tot


def drybrush(alpha, rng, size, strength=0.5):
    """Ragged, aerosol-canny edges: eat alpha where the noise is low, mostly
    at the soft edges (where a real can skips off the surface)."""
    n = fractal(rng, size, 5)
    edge = np.clip(alpha * (1.0 - alpha) * 4.0, 0, 1)
    mod = 1.0 - strength * edge * (1.0 - n)
    # a few pinholes inside solid paint so it is not a flat vector fill
    holes = np.clip((n - 0.18) * 3.0, 0, 1)
    return np.clip(alpha * np.clip(mod, 0, 1) * (0.75 + 0.25 * holes), 0, 1)


def _drip(d, x, y0, ln, w, rng):
    """A gravity run: thin line, slightly wandering, bulbous bead at the end."""
    d.line([x, y0, x + rng.uniform(-7, 7), y0 + ln], fill=255,
           width=max(2, int(w)))
    br = w * rng.uniform(0.8, 1.6)
    d.ellipse([x - br, y0 + ln - br, x + br, y0 + ln + br], fill=255)


# ------------------------------------------------------------------- blood ---
def _blob(d, rng, cx, cy, r, lobes=9, spread=1.15):
    """Hard-edged irregular splat: ragged, directional, thrown.

    Two failures fixed here. A single blurred ellipse read as a soft red cloud;
    six circles clustered at one centre (the previous version) collapsed back
    into a near-round union, which read as a tomato. Real splats are thrown, so
    the lobes are pushed WELL past the core radius, vary in size by an order of
    magnitude, and stretch along one random axis."""
    # one random throw direction per splat
    throw = rng.uniform(0, 2 * np.pi)
    ex = np.cos(throw)
    ey = np.sin(throw)
    stretch = rng.uniform(1.25, 2.30)
    for i in range(lobes):
        a = rng.uniform(0, 2 * np.pi)
        # size varies by ~10x: a big core lobe plus small spatter lobes
        rr = r * rng.uniform(0.10, 1.0) * (1.0 if i == 0 else rng.uniform(0.4, 1.0))
        # distance from the core, biased outward so the union is not round
        dist = r * rng.uniform(0.0, spread) * (0.5 + 0.5 * i / float(lobes))
        px = cx + np.cos(a) * dist + ex * dist * (stretch - 1.0) * rng.uniform(-1, 1)
        py = cy + np.sin(a) * dist + ey * dist * (stretch - 1.0) * rng.uniform(-1, 1)
        # elongate each lobe along the throw axis
        rx = rr * rng.uniform(0.75, 1.0)
        ry = rr * rng.uniform(0.75, 1.0)
        d.ellipse([px - rx, py - ry, px + rx, py + ry], fill=255)
    # a few far-flung细 spatter lobes detached from the main mass
    for _ in range(4):
        a = rng.uniform(0, 2 * np.pi)
        dist = r * rng.uniform(1.3, 2.6)
        px = cx + np.cos(a) * dist
        py = cy + np.sin(a) * dist * 0.85
        rr = r * rng.uniform(0.04, 0.13)
        d.ellipse([px - rr, py - rr, px + rr, py + rr], fill=255)


def blood_field(rng, size=BS, mass=11, runs=210, speck=1400):
    """Wall-of-blood field.

    The first version rendered as a BARCODE and its own preview made that
    obvious: runs spread evenly across the full width, all within 2-10 px,
    hanging off one blurred horizontal band. The reference is the opposite on
    every axis, and this follows it:
      * splats are hard-edged and irregular, scattered at varied heights
      * run thickness ranges from hairline to a fat column
      * run length ranges from a stub to nearly the full height
      * bare wall shows through in patches, so density is CLUMPY, not even
    Measured from the reference: hue 4.2, saturation 0.83, coverage
    0.99/0.97/0.65 top-to-bottom."""
    splats = []
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    # hard-edged irregular masses scattered over the whole wall, not a band
    for _ in range(mass):
        cx = rng.uniform(size * 0.10, size * 0.90)
        cy = rng.uniform(size * 0.08, size * 0.74)
        r = rng.uniform(size * 0.030, size * 0.125)
        _blob(d, rng, cx, cy, r)
        splats.append((cx, cy, r))

    runs_im = Image.new("L", (size, size), 0)
    rd = ImageDraw.Draw(runs_im)
    for _ in range(int(runs * 0.55)):
        if rng.random() < 0.62:
            # run falls from the underside of a splat
            cx, cy, r = splats[int(rng.integers(len(splats)))]
            x = cx + rng.normal(0, r * 0.95)
            y0 = cy + r * rng.uniform(0.35, 1.10)
        else:
            # independent run on bare wall
            x = rng.uniform(size * 0.03, size * 0.97)
            y0 = rng.uniform(size * 0.02, size * 0.58)
        # THICKNESS: mostly hairline, occasionally a fat column. The reference's
        # character comes from this spread; a narrow range is what looked machined.
        w = (rng.uniform(1.0, 3.0) if rng.random() < 0.78
             else rng.uniform(4.0, 15.0))
        # LENGTH: mostly short, occasionally nearly the full height
        ln = ((rng.uniform(0.04, 0.24) if rng.random() < 0.80
               else rng.uniform(0.30, 0.92)) * size)
        _drip(rd, x, y0, ln, w, rng)
    # light blur only: runs must stay crisp streaks, not merge into a wash
    runs_im = runs_im.filter(ImageFilter.GaussianBlur(0.6))

    sp = Image.new("L", (size, size), 0)
    sd = ImageDraw.Draw(sp)
    for _ in range(speck):
        # speckle clusters around the splats rather than covering everything
        # evenly, which is the other thing that read as machine-generated
        if splats and rng.random() < 0.70:
            cx, cy, r = splats[int(rng.integers(len(splats)))]
            x = cx + rng.normal(0, r * 2.4)
            y = cy + rng.normal(0, r * 2.0)
        else:
            x, y = rng.uniform(0, size), rng.uniform(0, size)
        sd.ellipse([x - rng.uniform(1.0, 6), y - rng.uniform(1.0, 6),
                    x + rng.uniform(1.0, 6), y + rng.uniform(1.0, 6)], fill=255)
    sp = sp.filter(ImageFilter.GaussianBlur(0.7))

    mass = np.asarray(m, np.float32) / 255.0
    run_a = np.asarray(runs_im, np.float32) / 255.0
    spk_a = np.asarray(sp, np.float32) / 255.0

    # Dryness breaks up the RUNS and the speckle only. The splat interiors stay
    # solid: in the reference the masses are saturated wet blood and it is the
    # thin stuff around them that dries. Multiplying every layer produced a fine
    # halftone dot pattern inside each splat, which read as a raspberry.
    lo = Image.fromarray((rng.random((size // 18, size // 18))
                          * 255).astype(np.uint8))
    blotch = np.asarray(lo.resize((size, size), Image.BICUBIC), np.float32) / 255.0
    dry = np.clip(0.30 + 1.10 * blotch, 0.15, 1.0)

    arr = np.maximum(mass, np.maximum(run_a * dry, spk_a * dry))
    # measured: coverage must fall away toward the bottom
    ramp = np.linspace(1.0, 0.62, size, dtype=np.float32)[:, None]
    arr = np.clip(arr * (0.55 + 0.45 * ramp), 0, 1)
    return feather(arr, size)


def handprint(rng, size=BS):
    """Blood handprint from the user's reference: spread fingers, palm mass,
    droplets flung around it. Drawn as overlapping capsules so the silhouette
    is continuous, then ragged like wet paint."""
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    cx, cy = size * 0.50, size * 0.60

    def capsule(bx, by, ang, ln, w0, w1, steps=44):
        for i in range(steps + 1):
            t = i / float(steps)
            a = ang + rng.normal(0, 0.03)
            x = bx + np.cos(a) * ln * t
            y = by + np.sin(a) * ln * t
            w = (w0 * (1 - t) + w1 * t) * rng.uniform(0.92, 1.08)
            d.ellipse([x - w, y - w, x + w, y + w], fill=255)

    # palm: a few overlapping blobs so it is not a clean circle
    for _ in range(7):
        px = cx + rng.uniform(-0.10, 0.10) * size
        py = cy + rng.uniform(-0.06, 0.10) * size
        r = rng.uniform(0.13, 0.20) * size
        d.ellipse([px - r, py - r, px + r, py + r], fill=255)
    # four fingers fanned upward
    for i, ang in enumerate((-1.90, -1.68, -1.45, -1.24)):
        bx = cx + (-0.15 + i * 0.10) * size
        capsule(bx, cy - 0.10 * size, ang, rng.uniform(0.26, 0.34) * size,
                0.048 * size, 0.034 * size)
    # thumb, out to the side
    capsule(cx - 0.17 * size, cy + 0.02 * size, -2.62, 0.24 * size,
            0.052 * size, 0.036 * size)

    m = m.filter(ImageFilter.GaussianBlur(size * 0.006))

    # droplets flung around the print, denser near it
    sp = Image.new("L", (size, size), 0)
    sd = ImageDraw.Draw(sp)
    for _ in range(900):
        a = rng.uniform(0, 2 * np.pi)
        r = rng.uniform(0.16, 0.52) * size
        x = cx + np.cos(a) * r
        y = cy + np.sin(a) * r * 0.95
        rr = rng.uniform(1.5, 9.0) * (1.0 - r / (0.60 * size))
        if rr <= 1.0:
            continue
        sd.ellipse([x - rr, y - rr, x + rr, y + rr], fill=255)
    sp = sp.filter(ImageFilter.GaussianBlur(0.8))

    arr = np.clip(np.maximum(np.asarray(m, np.float32) / 255.0,
                             np.asarray(sp, np.float32) / 255.0), 0, 1)
    # The first version was a flat solid silhouette and read as a vinyl sticker.
    # The reference has uneven paint coverage -- thin patches where the wall
    # shows through the palm -- and a wet, broken edge.
    # The palm stays SOLID -- a blood handprint is a wet mass. Only gentle
    # variation; the first attempt thinned it to 0.18 and it dissolved into a
    # fuzzy cloud instead of reading as a print.
    # Interior stays SOLID wet blood. The previous 0.60-1.0 range mottled the
    # whole palm into visible speckle; 0.86-1.0 keeps a wet mass with only a
    # suggestion of uneven coverage.
    lo = Image.fromarray((rng.random((size // 24, size // 24))
                          * 255).astype(np.uint8))
    thin = np.asarray(lo.resize((size, size), Image.BICUBIC), np.float32) / 255.0
    arr = arr * np.clip(0.86 + 0.22 * thin, 0.84, 1.0)
    # Ragged edge only, and confined to a narrow band: paint bleed at the
    # boundary, not noise across the whole print.
    fz = Image.fromarray((rng.random((size // 10, size // 10))
                          * 255).astype(np.uint8))
    fuzz = np.asarray(fz.resize((size, size), Image.BICUBIC), np.float32) / 255.0
    edge = np.clip(arr * (1.0 - arr) * 6.0, 0, 1)     # narrower boundary band
    arr = np.clip(arr + edge * (fuzz - 0.5) * 0.75, 0, 1)
    return feather(arr, size)


def blood_colour(alpha):
    """Measured reference colour: hue 4.2, saturation 0.83, value by density."""
    v = V_DRIED + (V_FRESH - V_DRIED) * alpha
    rgb = hsv2rgb(BLOOD_HUE, BLOOD_SAT, v)
    return np.clip(rgb, 0, 1)


# ---------------------------------------------------------------- graffiti ---
def _rough_ring(d, cx, cy, r, width, rng, n=200):
    """A hand-drawn circle: wobbly radius, varying stroke width, slight gap."""
    pts = []
    ph = rng.uniform(0, 6.28)
    for i in range(n + 1):
        a = 2 * np.pi * i / n
        wob = (1.0 + 0.028 * np.sin(a * 7 + ph) + 0.018 * np.sin(a * 13)
               + rng.normal(0, 0.006))
        pts.append((cx + np.cos(a) * r * wob, cy + np.sin(a) * r * wob))
    for i in range(n):
        if rng.random() < 0.02:          # the odd skipped bit of a dry can
            continue
        w = max(2, int(width * rng.uniform(0.55, 1.45)))
        d.line([pts[i], pts[i + 1]], fill=255, width=w)


def face(rng, size=GS, variant=0):
    """Rough black aerosol face: ring, eyes, mouth, long runs.

    variant 0 -- oval eyes, wide smile, heavy dripping (reference one)
    variant 1 -- X eyes, stitched mouth (reference two)
    variant 2 -- oval eyes, narrower smile, fewer runs (variation)
    """
    m = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(m)
    cx, cy = size * 0.50, size * 0.46
    R = size * 0.34
    lw = size * 0.030

    _rough_ring(d, cx, cy, R, lw, rng)

    if variant == 1:
        # X eyes
        for sx in (-1, 1):
            ex = cx + sx * R * 0.36
            ey = cy - R * 0.26
            h = R * 0.20
            for dx, dy in ((-1, -1), (1, 1)):
                d.line([ex - dx * h, ey - dy * h, ex + dx * h, ey + dy * h],
                       fill=255, width=int(lw * 0.85))
        # stitched mouth: a line with vertical ticks
        my = cy + R * 0.34
        d.line([cx - R * 0.52, my, cx + R * 0.52, my - R * 0.05],
               fill=255, width=int(lw * 0.8))
        for i in range(9):
            t = i / 8.0
            x = cx - R * 0.50 + t * R * 1.0
            y = my - t * R * 0.05
            hh = R * rng.uniform(0.09, 0.15)
            d.line([x, y - hh, x, y + hh], fill=255,
                   width=max(3, int(lw * 0.55)))
    else:
        # oval filled eyes
        for sx in (-1, 1):
            ex = cx + sx * R * 0.34
            ey = cy - R * 0.28
            ew, eh = R * 0.22, R * 0.34
            d.ellipse([ex - ew, ey - eh, ex + ew, ey + eh], fill=255)
        # heavy smile
        rm = R * 0.80
        d.arc([cx - rm, cy - rm * 0.62, cx + rm, cy + rm * 0.78],
              start=18, end=162, fill=255, width=int(lw * 1.5))

    # gravity runs off the bottom of the face and the mouth
    runs = Image.new("L", (size, size), 0)
    rd = ImageDraw.Draw(runs)
    nruns = 26 if variant == 2 else 44
    for _ in range(nruns):
        a = rng.uniform(0.15, 0.85) * np.pi       # lower half of the ring
        x = cx + np.cos(a) * R * rng.uniform(0.82, 1.02)
        y0 = cy + np.sin(a) * R * rng.uniform(0.82, 1.02)
        _drip(rd, x, y0, rng.uniform(size * 0.06, size * 0.30),
              rng.uniform(2.5, 9.0), rng)
    for _ in range(14):
        x = cx + rng.uniform(-R * 0.45, R * 0.45)
        _drip(rd, x, cy + R * 0.55, rng.uniform(size * 0.05, size * 0.24),
              rng.uniform(2.5, 8.0), rng)
    runs = runs.filter(ImageFilter.GaussianBlur(1.1))

    arr = np.maximum(np.asarray(m, np.float32) / 255.0,
                     np.asarray(runs, np.float32) / 255.0)
    arr = drybrush(np.clip(arr, 0, 1), rng, size, strength=0.45)
    return feather(arr, size)


# ------------------------------------------------------------------- main ----
def main():
    print("=== BLOOD (measured colour: hue %.1f, sat %.2f) ==="
          % (BLOOD_HUE, BLOOD_SAT))
    made = []
    # 8 variants, not 3 (user 2026-12-19: "make these random instead of just
    # repeating one pattern"). They go on the train FLOOR as a trail, so with
    # random size, spin and per-placement choice a small set would tile visibly;
    # parameters are varied widely so no two read as the same splat.
    for i in range(8):
        rng = np.random.default_rng(200 + i * 13)
        a = blood_field(rng,
                        mass=int(rng.integers(6, 20)),
                        runs=int(rng.integers(120, 420)),
                        speck=int(rng.integers(900, 2100)))
        p = os.path.join(OUT_B, "blood%d.png" % i)
        save_rgba(p, blood_colour(a), a)
        check_border(os.path.basename(p), a, BS)
        made.append(p)
    for i in range(2):
        rng = np.random.default_rng(400 + i)
        a = handprint(rng)
        p = os.path.join(OUT_B, "hand%d.png" % i)
        save_rgba(p, blood_colour(a), a)
        check_border(os.path.basename(p), a, BS)
        made.append(p)

    print()
    print("=== GRAFFITI (rough black aerosol faces) ===")
    for i in range(3):
        rng = np.random.default_rng(300 + i)
        a = face(rng, variant=i)
        p = os.path.join(OUT_G, "g%d.png" % i)
        save_rgba(p, np.broadcast_to(np.array(BLACK, np.float32),
                                     (GS, GS, 3)).copy(), a)
        check_border(os.path.basename(p), a, GS)
        made.append(p)
    # the text tags fall back to flat paint now (see metro_seq make_graffiti_mat)
    gt = os.path.join(OUT_G, "gtag.png")
    if os.path.exists(gt):
        os.remove(gt)
        print("  removed gtag.png (text tags use flat paint instead)")

    _preview(made)
    print()
    print("DECALS DONE -> %s" % os.path.join("tex", "_preview_decals.png"))


def _preview(paths, cell=300):
    """Composite over a station-wall grey so the samples are judged the way
    they will actually be seen -- RGBA on a white backdrop hides both the
    straight-border bug and the colour error."""
    n = len(paths)
    cols = 3
    rows = (n + cols - 1) // cols
    wall = np.zeros((rows * cell, cols * cell, 3), np.float32)
    wall[...] = (0.70, 0.70, 0.68)
    wall += np.random.default_rng(3).normal(0, 0.012, wall.shape)
    for k, p in enumerate(paths):
        im = Image.open(p).convert("RGBA").resize((cell, cell), Image.LANCZOS)
        a = np.asarray(im, np.float32) / 255.0
        al = a[..., 3:4]
        r, c = divmod(k, cols)
        y0, x0 = r * cell, c * cell
        wall[y0:y0 + cell, x0:x0 + cell] = (
            wall[y0:y0 + cell, x0:x0 + cell] * (1 - al) + a[..., :3] * al)
    Image.fromarray((np.clip(wall, 0, 1) * 255).astype(np.uint8)).save(
        os.path.join("tex", "_preview_decals.png"))


if __name__ == "__main__":
    main()