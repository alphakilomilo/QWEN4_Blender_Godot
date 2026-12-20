"""Build the full 64 s stereo audio bed for the metro sequence.

Rev 3 (2026-12-18): shared tunnel-IR reverb bus (glue), layered tunnel
approach, opened-up EQ + glue compression + 24-bit output. User: "too
isolated and artificial", "low quality ... high bitrate", "approaching
metro train sound in a tunnel".

Beat-synced (24 fps, 1530 frames). Sources are licence-verified Wikimedia
files (see audio_src/manifest.json); beds/transitions/stings are synthesised.
Outputs metro_audio.wav + a verification spectrogram/waveform + level report.
I can't audition, so the spectrogram + per-2s RMS are how I check the arc."""
import os
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.abspath(__file__))
WAV = os.path.join(BASE, "audio_src", "wav")
CHK = os.path.join(BASE, ".project-agent", "checks")
os.makedirs(CHK, exist_ok=True)

SR = 48000
FPS = 24
FRAMES = 1530
DUR = FRAMES / FPS                 # 63.75 s
N = int(round(DUR * SR))
rng = np.random.default_rng(7)

# ---- beat frames (mirror metro_seq.py) ----
B_ARRIVE = (73, 456)
B_DOORS_OPEN = (568, 598)
B_DOORS_CLOSE = (660, 690)
B_DEPART = 950
B_FLICKER = (1000, 1350)
B_WRAITH = 1484
PHONE_F = 860
LAUGH_F = 1150

def fs(f):  return int(round(f / FPS * SR))          # frame -> sample
def tt(n):  return np.arange(n) / SR

# ---------------- DSP helpers ----------------
def load(name_sub):
    for fn in os.listdir(WAV):
        if name_sub in fn and fn.endswith(".wav"):
            sr, d = wavfile.read(os.path.join(WAV, fn))
            x = d.astype(np.float64)
            if d.dtype == np.int16:   x /= 32768.0
            elif d.dtype == np.int32: x /= 2147483648.0
            if x.ndim > 1: x = x.mean(axis=1)
            return x, sr
    raise FileNotFoundError(name_sub)

def low(x, fc, order=4):
    fc = min(fc, SR / 2 - 1); b, a = signal.butter(order, fc / (SR / 2), "low")
    return signal.filtfilt(b, a, x)
def high(x, fc, order=4):
    fc = max(fc, 1.0); b, a = signal.butter(order, fc / (SR / 2), "high")
    return signal.filtfilt(b, a, x)
def band(x, lo, hi, order=3):
    lo = max(lo, 1.0); hi = min(hi, SR / 2 - 1)
    b, a = signal.butter(order, [lo / (SR / 2), hi / (SR / 2)], "band")
    return signal.filtfilt(b, a, x)
def noise(n): return rng.uniform(-1, 1, n)
def sine(f, n, ph=0.0): return np.sin(2 * np.pi * f * tt(n) + ph)
def sweep(f0, f1, n):
    f = np.linspace(f0, f1, n); return np.sin(2 * np.pi * np.cumsum(f) / SR)
def reverb(x, dur=2.0, decay=3.5, mix=0.5):
    ir = noise(int(dur * SR)) * np.exp(-decay * tt(int(dur * SR)))
    ir[0] = 3.0
    wet = signal.fftconvolve(x, ir)[:len(x)]
    wet /= (np.max(np.abs(wet)) + 1e-9)
    return x * (1 - mix) + wet * mix * np.max(np.abs(x) + 1e-9)
def resample_pitch(x, factor):
    """factor>1 = faster+higher; <1 = slower+lower."""
    return signal.resample(x, max(2, int(round(len(x) / factor))))
def fade(x, fi=0.01, fo=0.02):
    n = len(x); a = int(fi * SR); b = int(fo * SR)
    if a > 0: x[:a] *= np.linspace(0, 1, a)
    if b > 0: x[-b:] *= np.linspace(1, 0, b)
    return x

def wheel_squeal(n, f0=2600, wob=6.0):
    """Metallic rail/brake squeal: detuned sine cluster with vibrato."""
    t = tt(n); x = np.zeros(n)
    for det, g in ((1.0, 1.0), (1.008, 0.7), (0.991, 0.6)):
        f = f0 * det * (1 + 0.025 * np.sin(2 * np.pi * wob * t))
        x += np.sin(2 * np.pi * np.cumsum(f) / SR) * g
    return x / 2.3

def wheel_grind(n, rate=13.0):
    """Stick-slip wheel slip: ~rate Hz chopped band noise + low scrape
    + a metallic screech layer (user 2026-12-18: trains slip/grind when
    accelerating or decelerating)."""
    t = tt(n)
    # Wandering slip rate: a dead-even 12-16 Hz chop read as metronomic /
    # 'rhythmic' (user 2026-12-18). Slow noise undulation on the rate keeps
    # the stick-slip organic.
    w = low(noise(n), 1.2)
    w = w / (np.std(w) + 1e-9)
    phase = 2 * np.pi * np.cumsum(rate * (1 + 0.3 * w)) / SR
    gate = np.clip(0.5 + 0.5 * np.sin(phase
                 + 2.2 * np.sin(0.37 * phase)), 0, 1) ** 2
    x = band(noise(n), 200, 1500) * gate
    x += low(noise(n), 130) * 0.5 * gate
    x += wheel_squeal(n, 2100, 9.5) * 0.30 * gate
    return x

buf = np.zeros((N, 2))

# Shared tunnel IR -- every event sends to THE SAME space so the mix glues
# instead of reading as isolated one-shots (user: "too isolated and
# artificial", 2026-12-18). L/R use different seeds for width.
def _make_ir(seed, dur=2.6, decay=2.4):
    r = np.random.default_rng(seed)
    n = int(dur * SR)
    ir = r.uniform(-1, 1, n) * np.exp(-decay * tt(n))
    for ms, g in ((21, 0.5), (57, 0.4), (93, 0.3), (149, 0.22), (203, 0.15)):
        i = int(ms / 1000 * SR); m = int(0.004 * SR)
        ir[i:i + m] += g * r.uniform(-1, 1, m)      # early reflections
    ir = low(ir, 3200)                               # tunnels are dark
    ir[0] = 1.0
    return ir / np.max(np.abs(ir))

IR_L, IR_R = _make_ir(3), _make_ir(4)

def verb(x, amount=0.3, pan=0.0):
    """Stereo wet signal: x through the shared tunnel IRs, panned."""
    wl = signal.fftconvolve(x, IR_L)[:len(x)] * amount * np.sqrt((1 - pan) / 2)
    wr = signal.fftconvolve(x, IR_R)[:len(x)] * amount * np.sqrt((1 + pan) / 2)
    return np.stack([wl, wr], axis=1)

def place(x, start_f, gain=1.0, pan=0.0, wet=0.0):
    mono = x if x.ndim == 1 else x.mean(axis=1)
    if x.ndim == 1:
        x = x[:, None] * np.array([gain * np.sqrt((1 - pan) / 2),
                                   gain * np.sqrt((1 + pan) / 2)])
    else:
        x = x * gain
    s = fs(start_f); e = min(s + len(x), N)
    if e > s: buf[s:e] += x[:e - s]
    if wet > 0:
        w = verb(mono, wet, pan * 0.5)
        e2 = min(s + len(w), N)
        if e2 > s: buf[s:e2] += w[:e2 - s]

def write_wav24(path, sr, x):
    """24-bit PCM WAV, interleaved. scipy only writes 16/32-bit; user asked
    for quality ('low quality ... high bitrate', 2026-12-18) -- 24-bit is the
    delivery standard and the mux takes it straight to 320k AAC.

    BUGFIX 2026-12-18: the first version did s.view(np.uint8)[:, :3] on an
    (N,2) array -- view() flattens the last axis to (N,8), so [:, :3] kept the
    low 3 bytes of the LEFT channel only. The file came out half-length, ~2x
    speed, effectively mono (shipped broken in rev 3 and rev 4; the in-memory
    mix and spectrogram were fine, which is why element checks kept passing
    while the artifact was wrong). Explicit byte packing now, plus a
    read-back verification in the master section."""
    import struct
    n, ch = x.shape
    s = np.round(np.clip(x, -1, 1) * 8388607).astype(np.int64)
    raw = np.empty((n, ch, 3), dtype=np.uint8)
    for c in range(ch):
        v = s[:, c]
        raw[:, c, 0] = v & 0xFF
        raw[:, c, 1] = (v >> 8) & 0xFF
        raw[:, c, 2] = (v >> 16) & 0xFF
    raw = raw.reshape(-1)                      # interleave L R L R ...
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + raw.nbytes) + b"WAVE")
        f.write(b"fmt " + struct.pack("<IHHIIHH", 16, 1, ch, sr, sr * ch * 3,
                                      ch * 3, 24))
        f.write(b"data" + struct.pack("<I", raw.nbytes))
        f.write(raw.tobytes())

print("building ...")

# ---------------- 1. drone bed (whole piece, tension arc) ----------------
n = N; t = tt(n)
d  = sine(55, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.07 * t))
d += sine(82.5, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * t + 1))
d += sine(110, n) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.09 * t + 2))
d /= 3
dis = sine(116.5, n) * np.clip((t - 48) / 12, 0, 1) * 0.4      # minor-2 grind late
d += dis
amp = np.interp(t, [0, 3, 20, 40, 55, 61.5, 62.5, DUR],
                   [0.045, 0.05, 0.055, 0.07, 0.09, 0.15, 0.05, 0.03])
d = low(d * amp, 420)
place(d, 0, gain=1.0)

# ---------------- 2. platform air + hum (0 .. doors) ----------------
air = low(noise(fs(680)), 500) * 0.5
air *= np.interp(tt(len(air)), [0, 1, 24.5, 27], [0.9, 1, 1, 0])
place(air, 0, gain=0.05)
hum_n = fs(680); th = tt(hum_n)
hum = (sine(60, hum_n) + 0.5 * sine(120, hum_n) + 0.25 * sine(180, hum_n))
hum *= np.interp(th, [0, 1, 24.5, 27], [0.85, 1, 1, 0])
place(hum, 0, gain=0.020)
# Global faint moving air -- total silence between events read as 'dead';
# a barely audible bed keeps the whole piece connected ("flowly", user).
ga = band(noise(N), 180, 900) * 0.5
ga *= 0.5 + 0.5 * np.sin(2 * np.pi * 0.05 * tt(N) + 1.1)
place(ga, 0, gain=0.016)

# ---------------- 3. PA announcement (ominous, CUTS THROUGH) ----------------
# User: "pa announcements still not audible" (2026-12-18, on the FIXED rev-5
# file). Three compounding causes: (1) PLACEMENT COLLISION -- the old f130
# start put the phrase + 2 s echo tail straight through the arrival crescendo
# (bed peaks -12 dBFS on top of it); (2) reverb mix 0.6 left only 40 % dry
# speech smeared over 2.6 s; (3) no level normalisation, so a quiet source
# stretch stayed quiet. Now: earlier placement over the quiet platform bed,
# dry-weighted reverb, fixed target RMS, 3.4 kHz lowpass (speech formants
# survive), and the approach beds are DUCKED 45 % under the phrase -- the
# station going quiet for the announcement, which is realistic AND eerie.
pa, _ = load("Beijing Subway")
seg = pa[int(5 * SR):int(11.5 * SR)]               # ~6.5 s speech stretch
pa_p = resample_pitch(seg, 0.82)                   # darker / lower (-> ~7.9 s)
pa_p = low(pa_p, 3400)                             # muffled but formant-safe
pa_p = reverb(pa_p, dur=2.2, decay=2.8, mix=0.35)  # station echo, dry-weighted
pa_p *= 0.105 / (np.sqrt(np.mean(pa_p ** 2)) + 1e-9)   # fixed target RMS
# delayed ghost echoes
echo = np.zeros(len(pa_p) + int(2.0 * SR))
echo[:len(pa_p)] += pa_p
for k, g in ((0.35, 0.35), (0.7, 0.2), (1.1, 0.12)):
    o = int(k * SR); echo[o:o + len(pa_p)] += pa_p * g
pa_p = echo[:len(echo)]
pa_p = fade(pa_p, 0.05, 0.3)
PA_F = 30                    # 1.25 s: phrase ends ~11 s, before the bed peaks
place(pa_p, PA_F, gain=1.0, pan=-0.1)   # layer is already RMS-normalised
# Duck curve: the approach beds dip 45 % under the phrase (built BEFORE the
# beds are placed in section 4, which multiplies their signals by it).
pa_env = np.convolve(np.abs(pa_p), np.ones(int(0.15 * SR)) / (0.15 * SR),
                     mode="same")
pa_env /= (np.max(pa_env) + 1e-9)
duck = np.ones(N)
s0 = fs(PA_F); e0 = min(s0 + len(pa_env), N)
duck[s0:e0] *= 1.0 - 0.45 * pa_env[:e0 - s0]

# ---------------- 4. train approach in the tunnel ----------------
# You HEAR it before you see it: a distant tunnel rumble swelling from
# frame 10, growing into the visible approach, with a pressure-wave swell
# as the train fills the platform and the brakes bite. Sent through the
# shared tunnel IR so it lives in the same space as everything else.
far_n = fs(420)                          # runs to ~f430 so it MERGES into the
                                        # close rumble instead of cutting off
                                        # mid-swell at f310 (user: 'stops dead')
tfx = tt(far_n)
far = low(noise(far_n), 140) * 1.2
far *= np.interp(tfx, [0, 4, 12, 16, 17.4], [0, 0.25, 0.7, 0.85, 0.4])
far *= 0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * tfx)        # slow tunnel surge
place(far * duck[fs(10):fs(10) + len(far)], 10, gain=0.10, wet=0.5)

ap_n = fs(B_ARRIVE[1] - B_ARRIVE[0] + 44)   # tail runs past the stop into idle
ta = tt(ap_n)
# Deceleration curve (user: 'stops dead instead of coming to a stop over a
# distance', 2026-12-18). The old sweep(45->78) pitch RISE was an acceleration
# cue and the env slammed 1.0->0.0 in 0.7 s at the stop. Now: tone rises as
# the train nears, then SPINS DOWN through the braking phase while the level
# eases over ~5 s into the stopped-train idle bed -- no cut.
# Time origin here is B_ARRIVE[0]=f73, so the re-timed arrival lands at
# (253-73)/24 = 7.50 s (brakes bite) and (377-73)/24 = 12.67 s (full stop).
# These curves used to spin down over 10.5->16.8 s, i.e. they were still
# easing 100 frames AFTER the train had already stopped -- the same
# "braking not synced" complaint the squeal fix addressed, one layer up.
fr = np.interp(ta, [0, 4, 7.5, 9.0, 10.5, 12.0, 12.67],
                  [46, 64, 58, 42, 31, 27, 25])
rum = low(noise(ap_n), 300) * 1.4 + np.sin(2 * np.pi * np.cumsum(fr) / SR) * 0.5
rum += band(noise(ap_n), 300, 1200) * 0.25               # rail-scrape body
env = np.interp(ta, [0, 3, 6, 7.5, 9.5, 11.5, 12.67],
                  [0, 0.30, 0.78, 0.85, 0.55, 0.20, 0.10])
swell = np.interp(ta, [6, 9, 11, 12.5], [0, 0.65, 1.0, 0])  # pressure wave
place(rum * env * (1 + 0.8 * swell)
      * duck[fs(B_ARRIVE[0]):fs(B_ARRIVE[0]) + ap_n], B_ARRIVE[0], gain=0.30, wet=0.35)
# Frame the train begins braking / comes to a full stop. MOVED when the arrival
# was re-timed (user 2026-12-19: the train must already be ENTERING the station
# at the shoulder-glance rather than starting to move). It now starts at cruise
# 8.86 m/s from y=-120 instead of accelerating from rest at y=-110, so it stops
# at f377 (was f405). Measured by replicating _anim_train's integration,
# including the v*dt/2 discrete-braking undershoot that otherwise freezes the
# train 0.74 m short of the platform. Defined here because the settle bed below
# is the first consumer.
BRAKE_F, SETTLE_F = 253, 377

# Suspension settle as it comes to rest: soft damped thud so the stop lands
# with weight instead of switching off.
set_n = int(1.1 * SR)
settle = low(noise(set_n), 110) * np.exp(-tt(set_n) * 7.0) * 0.8
settle += band(noise(set_n), 300, 900) * np.exp(-tt(set_n) * 12) * 0.25
place(fade(settle, 0.01, 0.3), SETTLE_F, gain=0.14, wet=0.35)
# Brake squeal under deceleration -- SYNTHESISED. The German field recording
# 'Anfahrender Zug mit Flachstelle' was REMOVED 2026-12-18 (user: 'steam
# engine sound'): its wheel-flat-spot knock is a ~4 Hz chuff (confirmed on
# spectrogram) that read as a steam locomotive over the electric rumble.
# SYNCED to the REAL deceleration: _anim_train brakes from BRAKE_F and reaches
# the platform at SETTLE_F (integrated physics -- B_ARRIVE[1]=456 is NOT where
# the train actually stops). The squeal used to run f330->452 with the settle
# at f452, i.e. ~2 s AFTER the train had already stopped ('braking not synced',
# user 2026-12-19). Now it spans the true braking window and builds to the stop.
sq_n = fs(SETTLE_F - BRAKE_F)
sk = wheel_squeal(sq_n, 2650, 5.5) * 0.7 + wheel_squeal(sq_n, 3300, 8.0) * 0.3
sq_t = tt(sq_n); sq_d = sq_n / float(SR)
sk *= np.interp(sq_t, [0, 0.15 * sq_d, 0.55 * sq_d, 0.88 * sq_d, sq_d],
                [0, 0.45, 1.0, 0.70, 0])
place(fade(sk, 0.3, 0.12), BRAKE_F, gain=0.13, pan=0.15, wet=0.3)
hiss_n = int(1.6 * SR)
hiss = high(noise(hiss_n), 1800) * np.exp(-tt(hiss_n) * 2.2)
place(hiss, SETTLE_F, gain=0.13, wet=0.25)
# Stopped-train idle: the train sits at the platform with its HVAC running.
# Runs f460 -> f700 (THROUGH the door chime f568 and the close f660-690):
# the old f460-625 version faded out at 26.0 s, mid-boarding, leaving a
# -32 dB hole between chime and doors-close (user: 'stops dead' family of
# complaints, 2026-12-18). Fade now lands after the doors shut.
idl_n = fs(240)
ti = tt(idl_n)
idle = low(noise(idl_n), 150) * (0.7 + 0.3 * np.sin(2 * np.pi * 0.4 * ti))
idle += sine(50, idl_n) * 0.25 + sine(100, idl_n) * 0.12
idle += band(noise(idl_n), 700, 2600) * 0.10               # HVAC hiss
idle *= np.interp(ti, [0, 1.2, 8.6, 9.8], [0, 1, 1, 0])
place(idle, SETTLE_F + 10, gain=0.10, wet=0.3)

# ---------------- 5. interior bed (TTC ride, boarding -> end) ----------------
bed, _ = load("TTC Subway Line 1")
bedseg = bed[int(70 * SR):int(70 * SR) + fs(1000)]   # ~41 s of ride rumble
bedseg = low(bedseg, 2600)                            # opened up: 900 Hz read muffled
bedseg *= np.interp(tt(len(bedseg)), [0, 1.5, len(bedseg) / SR - 2, len(bedseg) / SR],
                    [0, 1, 1, 0.85])
bedR = np.roll(bedseg, int(0.013 * SR))               # 13 ms decorrelation = stereo width
place(np.stack([bedseg, bedR], axis=1), 575, gain=0.28)
# Underfloor rumble: the train is ALWAYS moving beneath the viewer -- a
# continuous 35-90 Hz bed under the whole ride fills the quiet holds (26 s
# post-chime, 58 s pre-reveal dipped to -33/-34 dB when the new footstep
# timbre lost its low energy) and reads as 'the train is real' (user:
# 'eerie and realistic', 2026-12-18).
uf_n = N - fs(590)
tu = tt(uf_n)
uf = low(noise(uf_n), 120) * 1.4 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.11 * tu + 0.7))
uf += sine(41, uf_n) * 0.25 * (0.6 + 0.4 * np.sin(2 * np.pi * 0.23 * tu))
uf *= np.interp(tu, [0, 3, tu[-1] - 4, tu[-1]], [0, 1, 1, 0])
place(uf, 590, gain=0.30)   # functional floor: 0.09-0.13 measured inaudible
                            # (-35 dB); pure sub content, masks nothing

# ---------------- 6. footsteps (walk) ----------------
def footstep(g=1.0):
    """Dry, solid footfall on hard platform flooring. The previous rev layered
    a broadband 'scuff' (fc*0.35..fc*2.8) over a 0.22 s reverb send -- a wet
    squelch that read as 'wading through puddles' (user 2026-12-19). Now: a
    fast low thump (sole striking hard floor) + a brief dry heel tick, near-
    zero reverb, per-step pitch/decay variation so no two steps match."""
    m = int(0.075 * SR)
    tm = tt(m)
    fc = rng.uniform(450, 1300)                        # per-step brightness
    f0 = rng.uniform(75, 125)                          # per-step pitch
    x = low(noise(m), f0 * 1.8) * np.exp(-tm * rng.uniform(45, 65)) * 0.75
    x += sine(f0, m) * np.exp(-tm * rng.uniform(35, 50)) * 0.25
    x += band(noise(m), fc * 0.8, fc * 2.2) * np.exp(-tm * rng.uniform(110, 160)) * 0.18
    return x * g
wf = 540        # camera walks from f529 (hurry to door, step in) -- silent
                # walking read as 'artificial' (user 2026-12-18); steps now
                # cover the board-the-train beats, not just the long aisle walk
while wf < 1430:
    gap = rng.uniform(0.48, 0.68)                     # ~1.5-2.1 steps/s, looser
    place(fade(footstep(rng.uniform(0.7, 1.2)), 0.005, 0.05),
          wf, gain=0.12, pan=rng.uniform(-0.3, 0.3), wet=0.05)
    wf += gap * FPS

# ---------------- 7. doors: chime open / close ----------------
chime, _ = load("OER 5200")
place(fade(chime, 0.01, 0.1), B_DOORS_OPEN[0], gain=0.30, wet=0.4)
doorc, _ = load("F Series4000")
place(fade(doorc, 0.02, 0.15), B_DOORS_CLOSE[1] - 4, gain=0.22, wet=0.35)

# ---------------- 8. phone notification ----------------
def ping():
    a_n = int(0.10 * SR); b_n = int(0.16 * SR)
    a = sine(880, a_n) * np.exp(-tt(a_n) * 20)
    b = sine(1318, b_n) * np.exp(-tt(b_n) * 13)
    out = np.zeros(a_n + b_n); out[:a_n] += a; out[a_n:] += b * 0.8
    return out
place(fade(ping(), 0.005, 0.05), PHONE_F, gain=0.22, pan=-0.2, wet=0.18)
place(fade(ping(), 0.005, 0.05), PHONE_F + 14, gain=0.12, pan=-0.2, wet=0.18)

# ---------------- 9. child laugh (distant, uncanny) ----------------
# User: "no child laugh either" (2026-12-18). Measured on the rev-5 file:
# the layer sat ~7 dB UNDER the flicker static in its window -- present in
# the file but a texture, not an event. Fix: fixed target RMS (+9.5 dB) so
# bursts ride clearly over the bed, plus a deeper/wider static duck below.
# If it reads too loud now, 0.05 below is the single knob.
laugh, _ = load("s011")
lseg = laugh[int(1.0 * SR):int(4.0 * SR)]
lseg = resample_pitch(lseg, 1.30)                    # higher / younger
# (echo now via the shared tunnel IR wet send -- one space for everything)
lseg = low(lseg, 5200)
lseg *= 0.7 + 0.3 * np.sin(2 * np.pi * 5.5 * tt(len(lseg)))   # faint unease tremolo
lseg *= 0.05 / (np.sqrt(np.mean(lseg ** 2)) + 1e-9)   # fixed target RMS
place(fade(lseg, 0.05, 0.4), LAUGH_F, gain=1.0, pan=-0.35, wet=0.6)

# Second laugh -- the GAP just before the final reveal sting (user 2026-12-19:
# "there is a gap just before final reveal music. fit a creepy child laugh in
# there"). The flicker cascade static ends f1350 and the sting lands
# B_WRAITH=1484; this sits at f1400, ~3.5 s out, so its tunnel-IR tail decays
# INTO the sting rather than stopping dead. Deliberately a DIFFERENT treatment
# from the f1150 laugh (later source segment, slower + lower, opposite pan) so
# the two never read as the same sample played twice.
l2, _ = load("s011")
l2 = l2[int(4.2 * SR):int(6.6 * SR)]
l2 = resample_pitch(l2, 0.92)                    # slower / lower = uncanny
l2 = low(l2, 3800)                               # distant, behind a wall
l2 *= 0.75 + 0.25 * np.sin(2 * np.pi * 3.1 * tt(len(l2)))
l2 *= 0.05 / (np.sqrt(np.mean(l2 ** 2)) + 1e-9)  # same fixed target RMS
place(fade(l2, 0.06, 0.5), 1400, gain=1.0, pan=0.30, wet=0.75)

# ---------------- 10. flicker cascade static (1000-1350) ----------------
fl_n = fs(B_FLICKER[1] - B_FLICKER[0]); tf = tt(fl_n)
prog = np.interp(tf, [0, fl_n / SR], [0, 1])
whine = sine(120, fl_n) + 0.4 * sine(240, fl_n)
whine *= (0.5 + 0.5 * np.sin(2 * np.pi * 7 * tf)) * prog
static = band(noise(fl_n), 1500, 7000) * (0.15 + 0.5 * prog)
# random zap bursts, denser over time
zaps = np.zeros(fl_n)
i = 0
while i < fl_n:
    rate = 0.10 - 0.07 * (i / fl_n)                  # gaps shrink 0.10s -> 0.03s
    i += int(max(0.02, rate * rng.uniform(0.4, 1.6)) * SR)
    z = int(0.03 * SR)
    if i + z < fl_n:
        zaps[i:i + z] += band(noise(z), 2000, 9000) * np.exp(-tt(z) * 90) * rng.uniform(0.5, 1.0)
# Duck the static bed around the child laugh: 65 % dip, sigma 1.3 s -- a
# wide, deep carve so the laugh reads as an EVENT cutting through the static
# (user: "no child laugh either", 2026-12-18; the old 55 %/0.9 s carve left
# it buried).
_duck = 1.0 - 0.65 * np.exp(-0.5 * ((tf - (LAUGH_F - B_FLICKER[0]) / FPS) / 1.3) ** 2)
place((whine * 0.5 + static + zaps) * prog * _duck, B_FLICKER[0], gain=0.16, wet=0.15)

# ---------------- 11. departure lurch ----------------
lu_n = int(1.4 * SR)
lurch = sweep(62, 34, lu_n) * np.exp(-tt(lu_n) * 3.0)
lurch += low(noise(lu_n), 200) * np.exp(-tt(lu_n) * 5) * 0.5
place(fade(lurch, 0.01, 0.2), B_DEPART, gain=0.26, wet=0.3)
# Wheelspin on acceleration: stick-slip grind strongest at the lurch, fading
# as the train gains grip, plus a lighter second burst as speed builds.
gr_n = fs(150)
gr = wheel_grind(gr_n, 12.0)
gr *= np.interp(tt(gr_n), [0, 0.15, 2.0, 4.5, 6.2], [0, 1.0, 0.55, 0.25, 0])
place(fade(gr, 0.02, 0.5), B_DEPART, gain=0.20, wet=0.25)
gr2_n = fs(70)
gr2 = wheel_grind(gr2_n, 16.0)
gr2 *= np.interp(tt(gr2_n), [0, 0.4, 2.2, 2.9], [0, 1, 0.6, 0])
place(fade(gr2, 0.02, 0.3), B_DEPART + 95, gain=0.12, pan=0.2, wet=0.2)

# ---------------- 12. reveal sting ----------------
st_n = int(3.0 * SR)
sub = sweep(85, 28, st_n) * np.exp(-tt(st_n) * 1.4)
whoosh = band(noise(st_n), 90, 2400)
whoosh *= np.interp(tt(st_n), [0, 0.5, 1.2, 3.0], [0, 1, 0.3, 0])
strings = np.zeros(st_n)
for f0, g in ((220, 1), (233, 0.8), (311, 0.6), (466, 0.4)):
    strings += signal.sawtooth(2 * np.pi * f0 * tt(st_n)) * g
strings = low(strings, 1800) * np.interp(tt(st_n), [0, 1.0, 2.0, 3.0], [0, 0.7, 0.5, 0])
sting = sub * 0.9 + whoosh * 0.5 + strings * 0.35
place(fade(sting, 0.02, 0.6), B_WRAITH, gain=0.30, wet=0.4)

# ---------------- master ----------------
print("mastering ...")
fi = int(0.4 * SR); buf[:fi] *= np.linspace(0, 1, fi)[:, None]
fo = int(1.6 * SR); buf[-fo:] *= np.linspace(1, 0, fo)[:, None]
# High-cut 22 Hz -- inaudible sub was eating headroom ("low quality", user).
b_hp, a_hp = signal.butter(2, 22 / (SR / 2), "high")
buf = signal.filtfilt(b_hp, a_hp, buf, axis=0)
# Air shelf: ~+2.5 dB above 6 kHz. Everything was over-lowpassed before
# (beds at 900 Hz, drone at 420) which read as muffling, not atmosphere.
lo = signal.filtfilt(*signal.butter(2, 6000 / (SR / 2), "low"), buf, axis=0)
buf = lo + 1.33 * (buf - lo)
# Glue compression, 2.2:1 above -20 dBFS in 200 ms windows, smoothed gain --
# pulls the one-shots together into one space and lifts the average level.
win = int(0.2 * SR); step = win // 2
sw = np.lib.stride_tricks.sliding_window_view(np.abs(buf).max(axis=1), win)[::step]
rms = np.sqrt((sw ** 2).mean(axis=1)) + 1e-9
thr = 0.10
g = np.where(rms > thr, (thr / rms) ** 0.55, 1.0)
k = np.exp(-1 / 1.5)                                   # ~150 ms of program time
g = np.clip(signal.lfilter([1 - k], [1, -k], g), 0.12, 1.0)
gfull = np.repeat(g, step)
if len(gfull) < N:
    gfull = np.pad(gfull, (0, N - len(gfull)), constant_values=g[-1])
buf *= gfull[:N, None]
# Makeup to -1 dBFS peak
buf *= 0.891 / (np.max(np.abs(buf)) + 1e-9)
out_wav = os.path.join(BASE, "metro_audio.wav")
write_wav24(out_wav, SR, buf)
rms_all = np.sqrt(np.mean(buf ** 2))
print("wrote", out_wav, "%.1fs peak %.2f rms %.1f dBFS (24-bit)"
      % (len(buf) / SR, np.max(np.abs(buf)), 20 * np.log10(rms_all)))
# Read-back verification -- verify the ARTIFACT, not the buffer. The rev-3/4
# write bug produced a half-length file that every in-memory check missed;
# this assertion would have caught it on the first broken build.
rb, rd = wavfile.read(out_wav)
assert rd.shape == buf.shape, "read-back shape %s != %s" % (rd.shape, buf.shape)
assert abs(len(rd) / SR - DUR) < 0.01, \
    "read-back length %.2fs != %.2fs" % (len(rd) / SR, DUR)
diff = np.max(np.abs(rd.astype(np.float64) / 2 ** 31 - buf))
assert diff < 1e-5, "read-back mismatch %.2e" % diff
print("read-back VERIFIED: %d frames = %.2fs, max dev %.2e (24-bit quant.)"
      % (len(rd), len(rd) / SR, diff))

# ---------------- verification ----------------
mono = buf.mean(axis=1)
fig, ax = plt.subplots(2, 1, figsize=(16, 9))
ax[0].plot(np.arange(N) / SR, buf[:, 0], lw=0.3, color="#4aa3ff", label="L")
ax[0].plot(np.arange(N) / SR, buf[:, 1], lw=0.3, color="#ff7a4a", alpha=0.6, label="R")
for f, lab in [(B_ARRIVE[0], "arrive"), (B_DOORS_OPEN[0], "doors"),
               (B_DEPART, "lurch"), (B_FLICKER[0], "flicker"), (B_WRAITH, "reveal")]:
    ax[0].axvline(f / FPS, color="w", ls="--", lw=0.6); ax[0].text(f / FPS, 0.9, lab, color="w", fontsize=7)
ax[0].set_xlim(0, DUR); ax[0].set_ylim(-1, 1); ax[0].legend(loc="upper right")
ax[0].set_title("metro_audio.wav -- waveform"); ax[0].set_ylabel("amp")
f2, t2, S2 = signal.spectrogram(mono, fs=SR, nperseg=2048, noverlap=1536)
ax[1].pcolormesh(t2, f2, 10 * np.log10(S2 + 1e-12), shading="nearest", cmap="magma")
ax[1].set_yscale("log"); ax[1].set_ylim(40, 12000); ax[1].set_xlim(0, DUR)
ax[1].set_title("spectrogram"); ax[1].set_ylabel("Hz"); ax[1].set_xlabel("s")
plt.tight_layout()
vp = os.path.join(CHK, "audio_final.png"); plt.savefig(vp, dpi=85); plt.close()
print("wrote", vp)

print("\n-- RMS per 2 s (dBFS) --")
for s0 in range(0, int(DUR), 2):
    # SECONDS -> samples (fs() takes FRAMES -- using it here mislabelled the
    # first 2.7 s of the file as the whole 64 s arc; found 2026-12-18)
    a, b = int(s0 * SR), int(min(s0 + 2, DUR) * SR)
    segm = buf[a:b]
    rms = np.sqrt(np.mean(segm ** 2)) + 1e-9
    print("  %5.1fs  %6.1f dB" % (s0, 20 * np.log10(rms)))