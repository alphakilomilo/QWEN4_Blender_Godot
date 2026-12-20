# How this was built — the whole pipeline

This document is the reproducible account of the project: what each stage is,
what actually drove it, and the decisions that were forced by evidence rather
than preference. Read it alongside `README.md` (which has the run commands).

---

## 0. The short version

```
metro_seq.py ──(bpy, headless)──> metro_sequence.blend
                                        │
                              fix_tunnels.py (bpy)   <-- MANDATORY, see §2
                                        │
                              export_godot.py (bpy)
                                        │
                     godot/assets/{metro_sequence.glb, anim.json, scene.json}
                                        │
                        Godot 4.7.1 main.gd (GDScript driver)
                                        │
                              godot_frames/frame_0001..3825.png
                                        │
                                  encode_seq.py
                                        │
                                metro_sequence.mp4
                                        │
   audio_build.py ──> metro_audio.wav ──┴── mux_audio.py ──> metro_final.mp4
```

Three different runtimes are involved, and the important thing to understand
about this project is **how each one was driven**. They were not all driven the
same way, and that asymmetry is deliberate.

---

## 1. What drove Blender: `bpy` scripts, not an API bridge

This is the single most asked-about detail, so: **there is no MCP server, no
live API bridge, and no persistent Blender session anywhere in this pipeline.**

Blender was driven entirely by writing ordinary Python files and running them
headless:

```
blender --background --python metro_seq.py
```

Every frame, object, material, light, camera move and keyframe in the project is
the product of Python executing against `bpy` — Blender's own Python module.
The loop was:

1. Write or edit a `.py` file with a text editor.
2. Run it headless against the scene.
3. Read the `print()` output it produced.
4. Go back to 1.

Why that choice, given it sounds slower than poking a live session:

- **Headless runs are reproducible.** The same script on the same inputs always
  produces the same `.blend`. A live session accumulates invisible state —
  selected objects, orphaned data-blocks, a modifier you applied ten minutes ago
  and forgot — and that state is exactly what you cannot reproduce when someone
  else clones the repo.
- **The scene is ~3,300 objects.** Building it by hand is not a thing that
  happens. `metro_seq.py` is ~3,200 lines and it *is* the scene description.
- **It's scriptable at the level that matters.** Booleans, UV projection,
  per-object scale fixes and material assignment are all loops in Python. There
  is no UI operation that does "apply this boolean to 15 objects with correct
  world-space cutters" reliably.

The one caveat: `--background` means no viewport. Every verification in this
project is therefore either (a) a `print()` from inside the script, (b) a
headless render, or (c) a separate probe script that reopens the saved `.blend`
and reads it back. That third one matters more than it sounds — see §6.

### The scripts, in the order they matter

| Script | Runtime | Role |
|---|---|---|
| `metro_seq.py` | `bpy` | The scene. ~3,200 lines. Geometry, materials, lights, camera, all keyframes. Writes `metro_sequence.blend`. |
| `fix_tunnels.py` | `bpy` | Patches the tunnels in the saved `.blend`. **Must run after every rebuild.** |
| `export_godot.py` | `bpy` | Serialises the scene to glTF + JSON for Godot. |
| `make_ads.py`, `make_decals.py`, `make_seat_fabric.py` | Pillow + numpy | Generate the ad posters, blood/graffiti decals and seat fabric textures procedurally. No hand-painted art. |
| `audio_build.py` | numpy + scipy | Builds the whole sound bed. See §4. |
| `encode_seq.py`, `mux_audio.py` | ffmpeg | Frames → video, then video + audio. |

Note what is *not* in that table: no `.bat` or `.ps1` wrappers are published.
They existed locally but were nothing but absolute paths into one machine's
home directory, so they were dropped rather than shipped broken. The command
lines you need are in `README.md`.

---

## 2. `fix_tunnels.py` is not optional

The original build used solid cube tunnel boxes. The train and the camera fly
*through* them, and because the geometry is solid you get a fully black frame
for as long as the near camera clip plane is inside the box — frames 3094–3103
in the delivered cut.

`fix_tunnels.py` replaces those solids with hollow concrete tubes plus dim
streaming lights. It is idempotent: it deletes any previous `Tun*` geometry and
lights before rebuilding, so it can be re-run safely.

It patches the **saved `.blend` after the build**, because `metro_seq.py`
regenerates the file from scratch every time. If you rebuild and forget this
step, the black frames come back. It is the one genuinely easy-to-miss step in
the whole pipeline, and it cost real debugging time before the cause was
isolated.

---

## 3. The Blender → Godot export, and the coordinate problem

`export_godot.py` writes three files into `godot/assets/`:

- **`metro_sequence.glb`** — all static geometry and materials, with textures
  embedded.
- **`anim.json`** — per-frame animation: camera transform, animated object
  transforms, light energies, light positions, object visibility.
- **`scene.json`** — material properties, light types and colours, fog, camera
  settings.

### Why the export exists at all

Godot cannot read a `.blend`. Rather than rebuild the scene by hand in the Godot
editor (which would mean maintaining two copies of everything), the scene is
serialised to a neutral format and `main.gd` reconstructs it at runtime from
those three JSON/GLB files. The Blender script remains the single source of
truth.

### The coordinate conversion — the hardest part of the port

Blender is **Z-up**. glTF is **Y-up**. So geometry and animation arrive in
Godot needing a conversion, and getting it subtly wrong produces something that
looks *almost* right, which is much worse than looking obviously wrong.

The conversion matrix is a −90° rotation about X:

```
C3 = Basis(Vector3(1, 0, 0), -PI/2)      # maps (x, y, z) -> (x, z, -y)
```

Applied differently depending on where the thing sits in the hierarchy:

- **Top-level cameras and lights** (no parent): `pos = C3 * p`,
  `basis = C3 * B`.
- **Objects parented inside the imported glTF hierarchy**: their local
  transforms must be *conjugated*, not just rotated —
  `G = C3 * B * C3^-1` — because the parent's own conversion has already been
  applied to the space they live in.
- **Scale** permutes to `(sx, sz, sy)` under the same rotation.

This is documented in the header comment of `main.gd` because it is the thing
that will bite you first if you modify either side.

### Animation data is not uniformly dense

`anim.json` is **dense for the camera** (a transform per frame, because the
camera move is the thing you cannot fudge) and **sparse for animated objects**.
The export samples animated objects only where their value actually changes.

This has a practical consequence that is easy to get caught by: if you write a
test that measures something about object motion over a fixed frame range, a
sparse track can contain *zero* samples in that range, or the samples can span
far more time than you expect. Several false conclusions in this project came
from exactly that. Locate windows from the data; never assume a frame range is
contiguous.

### Two traps that cost hours

**The unit-cube UV trap.** `_box()` in `metro_seq.py` creates every mesh as a
unit cube (local vertices from −1 to 1 on all axes) and stores the real
physical size on `obj.scale`. So a 128 m platform slab is a unit cube scaled by
`(2.5, 64, 0.6)`.

Blender's built-in `bpy.ops.uv.cube_project` projects in **local** space and
ignores `obj.scale` entirely. The result: the whole 128 m slab gets mapped to a
single 0–1 UV stretch — one 2K texture smeared across the entire surface — and
it **fails silently**, raising nothing. It just looks wrong in the render.

The fix in use is a hand-written `uv_cube_project()` that computes
`uv = local * obj.scale / tile`, projecting each polygon on the two axes
perpendicular to its normal. The `tile` argument is metres-per-repeat, so
different materials get physically consistent texel density.

Verify UV work by comparing the resulting `uv_span` against
`max(dimensions) / tile`. Do **not** verify by checking that a `uv_layer`
exists — it will exist, and be wrong.

**The material-name trap.** The companion helper `uv_project_by_mat()` matches
on **material names**, not object names. Passing an object-name set to it
matches nothing and silently leaves everything unprojected — same silent
failure, same symptom.

---

## 4. The audio

`audio_build.py` synthesises the entire mix. Nothing in it is a recording of
the actual events; it is built to the animation's beat sheet.

- **Inputs**: a small set of third-party recordings in `audio_src/wav/` (train
  ambience, door chimes, a footstep, laughter) listed with their licences in
  `audio_src/manifest.json` and credited in `CREDITS.md`.
- **Everything else is generated**: the approach rumble envelope, the brake
  squeal, the settle thump, the brake hiss, the idle bed, the stings. These are
  numpy-synthesised and shaped against the frame numbers in the animation.
- **Output**: 24-bit / 48 kHz stereo WAV, length-matched to the video so the
  mux cannot drift.

Two details worth recording:

**24-bit output is hand-written.** scipy's `wavfile` only writes 16- or
32-bit PCM. The mix needed 24-bit, so `write_wav24()` emits the RIFF/`fmt`/
`data` chunks directly with `struct.pack`. An earlier version of this wrote
only the low three bytes of the left channel and produced a file half the
intended length — the kind of bug that a read-back check catches immediately,
which is why the script verifies its own output.

**Sync is the whole job.** The audio is beat-mapped to the animation: the brake
squeal starts and ends on the braking frames, the thump lands on the frame the
train settles. Getting this wrong is what made an earlier cut feel "rushed and
computer-generated" — the events were present but not on the beats. The
approach-rumble envelope was re-timed, and a second child laugh was placed in
the gap before the reveal sting specifically so it would not read as the first
one repeated.

---

## 5. Why Godot instead of native Cycles rendering

This was not an aesthetic choice. **The GPU could not finish the job.**

Rendering was originally Cycles on the GPU. Repeated driver timeout-and-recovery
(TDR) events killed it:

- 724 `LiveKernelEvent` entries over roughly 30 hours of rendering.
- This persisted **after a reboot** and after setting `TdrDelay=10` in the
  registry — i.e. it was not a one-off hang or an over-eager watchdog.
- Of 1,530 intended frames, only **464 completed**.

Long single-pass GPU renders were not a viable path to a 63-second film, so the
render was moved to Godot's realtime rasteriser. The trade:

| | Cycles (GPU) | Godot (realtime) |
|---|---|---|
| Completed frames | 464 / 1530, then TDR death | 3825 / 3825, no failures |
| Per-frame | minutes, and unstable | ~2.5–3.9 fps capture, steady |
| Determinism | noisy sampling | exactly reproducible |
| Look | true path tracing | approximated |

The honest summary: **Godot is a compromise on image quality in exchange for
finishing at all.** What it costs you, and what was done about it:

- **No path-traced global illumination.** Replaced with baked/AO-style shading
  plus real `AreaLight3D` sources for the interior.
- **No true volumetrics.** Fog is Godot's exponential volume fog with
  hand-tuned density and a little self-emission to soften harsh shadows.
- **No real refraction.** Window glass is alpha-blend see-through, not
  transmission.
- **No motion blur.** Mitigated by capturing at 60 fps rather than 24.
- **Bloom approximates** the emissive glow via Godot's glow pass.

The tuning knobs for all of the above are the constants at the top of
`main.gd` (`LIGHT_GAIN`, `FOG_GAIN`, `FOG_EMISSION`, `GLOW_LEVEL`, and the rest).
The intended iteration loop is: render one test frame, look at it, adjust a
constant, repeat — not re-render everything.

---

## 6. How the result was verified (and how it lied)

Worth reading, because most of the real bugs in this project were found by
measurement, and several measurements were themselves wrong.

**The `.blend` is not ground truth for "what the render will look like."** A
common failure mode here was probing the saved file, concluding a fix had
landed, and then seeing the problem still in the render — because the probe was
reading a stale file or stale data. The rule that came out of it: verify
against the artefact you actually care about (the rendered frame), not a proxy.

**Sparse animation data invalidates fixed-frame tests.** Covered in §3. Four
separate attempts to answer "does the train still shake after it stops?" gave
bogus answers before the method was fixed, because each one assumed a frame
window that the sparse export did not actually cover.

**A measurement can be wrong in a way that looks like a result.** A full-file
VMAF check returned **0.061** — a number that would mean the video was garbage.
It was frame misalignment from putting seek flags on two inputs at once. The
fix was to feed both inputs unseeked so the comparison is 1:1 by construction.
A broken measurement is worse than no measurement, because it gets believed.

**Byte-size equality is not identity.** Comparing a GLB-embedded image against a
file on disk by size proves nothing — re-encoding changes the size. Compare
downsampled pixels. (This is how a false "the exporter is swapping textures"
alarm was raised and then disproved: every textured material matched its
intended map to within 0.0000 mean pixel distance.)

**glTF texture indexing.** `material.pbrMetallicRoughness.baseColorTexture.index`
addresses the top-level `textures[]` array; each texture's `source` field then
addresses `images[]`. Using the index directly against `images[]` skips a level
and yields a plausible-looking but arbitrary mapping.

---

## 7. Encoding: measured, not guessed

The delivery encode was chosen by scoring candidates against the **lossless
source frames** with full-file VMAF, not by eye:

| setting | size | VMAF |
|---|---|---|
| libx264 crf 17 slow | 79.3 MiB | 97.97 |
| libx264 crf 19 slow | 60.0 MiB | 96.97 |
| **libx265 crf 20 slow** | **37.3 MiB** | **97.51** |

Two findings from that exercise that are easy to re-learn the hard way:

- **Encoder presets are not the lever.** Moving to `preset slower` gained 0.2%,
  and `-tune film` made the file *bigger*. CRF and codec choice are the whole
  story here.
- **`preset medium` with x265 is a trap.** It saves more (−64%) but costs about
  2 VMAF points — a real, visible loss. Keep `slow`.

`encode_seq.py` defaults to libx265/crf 20/slow, overridable with the
`METRO_CODEC` / `METRO_CRF` / `METRO_PRESET` environment variables. Set
`METRO_CODEC=libx264` if you need maximum player compatibility.

---

## 8. If you want to change something

- **Geometry, animation, lighting, materials** → edit `metro_seq.py`, then run
  the rebuild **and `fix_tunnels.py`**, then re-export.
- **Look (fog, glow, light levels, glass)** → edit the constants at the top of
  `main.gd` and iterate on single test frames. No rebuild needed.
- **Audio** → edit `audio_build.py`. The beat sheet is keyed to the same frame
  numbers as the animation, so animation timing changes may need audio retiming.
- **Textures** → the generators in §1 are the source. `tex/pbr2k/` holds the
  downloaded PBR scans.

If you only remember one thing: **never edit the `.blend` by hand.** It is a
build artefact. Change the script that produces it, or the change will vanish
the next time anything is rebuilt.