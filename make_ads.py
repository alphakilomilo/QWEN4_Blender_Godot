"""make_ads.py -- vintage transit ad posters, generated (license-safe).

Landscape strips 640x144 (train-interior ad panels above the windows) and
vertical posters 320x448 (platform poster frames). Aged with grain, stains
and edge wear so they read as period pieces inside the horror carriage.

Run:  py make_ads.py     ->  tex\\ads\\ad_*.jpg, poster_*.jpg
"""
import os
import random

from PIL import Image, ImageDraw, ImageFont, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tex", "ads")
os.makedirs(OUT, exist_ok=True)
FONTS = r"C:\Windows\Fonts"


def F(name, size):
    try:
        return ImageFont.truetype(os.path.join(FONTS, name), size)
    except Exception:
        return ImageFont.load_default()


def rgb(t):
    return tuple(int(c * 255) for c in t)


def age(img, rng, n_stains=4):
    """Grain + stains + edge wear + slight fade. Returns a new RGB image."""
    img = img.convert("RGBA")
    w, h = img.size
    # stains: dark blurred blobs
    stain = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(stain)
    for _ in range(n_stains):
        x, y = rng.randint(0, w), rng.randint(0, h)
        r = rng.randint(max(6, w // 22), max(14, w // 7))
        sd.ellipse([x - r, y - r, x + r, y + int(r * 0.7)],
                   fill=(32, 24, 14, rng.randint(22, 64)))
    stain = stain.filter(ImageFilter.GaussianBlur(7))
    img = Image.alpha_composite(img, stain)
    # edge wear: progressively darker border rings
    wear = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    wd = ImageDraw.Draw(wear)
    for i in range(12):
        a = int(46 * (1 - i / 12))
        wd.rectangle([i, i, w - 1 - i, h - 1 - i], outline=(18, 12, 6, a))
    img = Image.alpha_composite(img, wear)
    # grain
    g = Image.effect_noise((w, h), 24).convert("L")
    gg = Image.merge("RGBA", (g, g, g, Image.new("L", (w, h), 24)))
    img = Image.alpha_composite(img, gg)
    # slight fade / desaturation
    img = Image.blend(img.convert("RGB"),
                      img.convert("L").convert("RGB"), 0.12)
    return img.convert("RGB")


# (bg, cream, ink, accent, headline, sub, brand)
STRIPS = [
    ((0.60, 0.14, 0.11), (0.88, 0.82, 0.68), (0.12, 0.08, 0.06), (0.88, 0.68, 0.22),
     "COLA-MAX", "TASTE THE SIGNAL", "ICE COLD - ALL NIGHT"),
    ((0.10, 0.10, 0.12), (0.85, 0.72, 0.20), (0.90, 0.85, 0.70), (0.95, 0.80, 0.15),
     "VOLT-CO", "BATTERIES THAT OUTLAST THE NIGHT", "FOR TORCHES & TRAMS"),
    ((0.30, 0.08, 0.12), (0.82, 0.74, 0.60), (0.10, 0.06, 0.05), (0.75, 0.60, 0.30),
     "HOTEL LUX", "ROOMS BY THE HOUR", "ASK FOR MR. K - ROOM 7"),
    ((0.72, 0.18, 0.10), (0.90, 0.84, 0.66), (0.13, 0.08, 0.05), (0.92, 0.75, 0.18),
     "SUBWAY SAM'S", "HOT DOGS - 25 CENTS", "OPEN TILL THE LAST TRAIN"),
    ((0.12, 0.26, 0.16), (0.86, 0.80, 0.64), (0.08, 0.09, 0.06), (0.80, 0.68, 0.35),
     "CRESCENT INS.", "WE'LL SEE YOU COMING", "POLICY NO. 0047"),
    ((0.12, 0.20, 0.38), (0.84, 0.78, 0.64), (0.09, 0.07, 0.06), (0.85, 0.45, 0.15),
     "NYCAR OILS", "ENGINEERED FOR THE UNDERGROUND", "CHANGE THEM AT 23:47"),
]

POSTERS = [
    ((0.35, 0.07, 0.09), (0.85, 0.78, 0.62), (0.10, 0.06, 0.05), (0.85, 0.68, 0.30),
     "THE GRAND", "LAST SHOWING TONIGHT", "THEATRE - 11:55 PM"),
    ((0.52, 0.47, 0.38), (0.88, 0.84, 0.72), (0.15, 0.12, 0.08), (0.45, 0.20, 0.12),
     "LOST DOG", "HAVE YOU SEEN HER?", "SHE WAITS ON PLATFORM 9"),
]


def make_strip(spec):
    bg, cream, ink, accent, head, sub, brand = spec
    W, H = 640, 144
    img = Image.new("RGB", (W, H), rgb(cream))
    d = ImageDraw.Draw(img)
    # left brand block + logo ring
    d.rectangle([0, 0, 190, H], fill=rgb(bg))
    d.ellipse([58, 32, 132, 106], outline=rgb(accent), width=6)
    d.text((95, 70), brand[0], font=F("impact.ttf", 46), fill=rgb(accent), anchor="mm")
    # headline + sub + brand line
    d.text((212, 30), head, font=F("impact.ttf", 40), fill=rgb(ink))
    d.text((214, 84), sub, font=F("arialbd.ttf", 18), fill=rgb(ink))
    d.text((214, 110), brand, font=F("arial.ttf", 13), fill=rgb(bg))
    # right accent strip + border
    d.rectangle([W - 26, 0, W, H], fill=rgb(accent))
    d.rectangle([5, 5, W - 32, H - 6], outline=rgb(ink), width=3)
    return img


def make_poster(spec):
    bg, cream, ink, accent, head, sub, brand = spec
    W, H = 320, 448
    img = Image.new("RGB", (W, H), rgb(cream))
    d = ImageDraw.Draw(img)
    # header band + headline
    d.rectangle([0, 0, W, 148], fill=rgb(bg))
    d.text((W // 2, 52), head, font=F("impact.ttf", 44), fill=rgb(accent), anchor="mm")
    d.text((W // 2, 108), sub, font=F("arialbd.ttf", 16), fill=rgb(cream), anchor="mm")
    # middle "art" block: vertical gradient + ring motif
    art = Image.new("RGB", (W - 40, 190), rgb(bg))
    ad = ImageDraw.Draw(art)
    bgc, acc = rgb(bg), rgb(accent)
    for i in range(190):
        t = i / 190.0
        c = tuple(int(bgc[k] * (1 - t) + acc[k] * t * 0.55) for k in range(3))
        ad.line([(0, i), (W - 40, i)], fill=c)
    ad.ellipse([W // 2 - 20 - 55, 40, W // 2 - 20 + 55, 150],
               outline=rgb(cream), width=4)
    img.paste(art, (20, 168))
    # footer
    d.text((W // 2, 388), brand, font=F("arialbd.ttf", 17), fill=rgb(ink), anchor="mm")
    d.text((W // 2, 414), "PLATFORM NOTICE", font=F("arial.ttf", 12),
           fill=rgb(ink), anchor="mm")
    d.rectangle([6, 6, W - 7, H - 7], outline=rgb(ink), width=3)
    return img


def main():
    rng = random.Random(11)
    for i, s in enumerate(STRIPS):
        make_strip(s).save(os.path.join(OUT, "ad_%d.jpg" % i), quality=88)
    for i, s in enumerate(POSTERS):
        make_poster(s).save(os.path.join(OUT, "poster_0.jpg" if i == 1
                                      else "poster_1.jpg"), quality=88)
    # contact sheet for review
    ims = [Image.open(os.path.join(OUT, f)).convert("RGB") for f in
           ("ad_0.jpg", "ad_1.jpg", "ad_2.jpg", "ad_3.jpg", "ad_4.jpg", "ad_5.jpg",
            "poster_0.jpg", "poster_1.jpg")]
    sheet = Image.new("RGB", (660, 160 * 3 + 470), (24, 24, 24))
    y = 0
    for im in ims[:6]:
        sheet.paste(im, (10, y))
        y += 150
    sheet.paste(ims[6], (10, y + 6))
    sheet.paste(ims[7], (350, y + 6))
    sheet.save(os.path.join(OUT, "sheet_ads.png"))
    print("wrote 6 strips + 2 posters + sheet ->", OUT)


if __name__ == "__main__":
    main()