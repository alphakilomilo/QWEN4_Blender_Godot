"""encode_seq.py -- PNG sequence in seq_frames\\ -> metro_sequence.mp4 (H.264).

Blender 5.2 on this machine refuses FFMPEG output (the file_format enum
rejects "FFMPEG" in every scene -- verified by probe across scenes and
settings), so encoding uses the static ffmpeg binary bundled with the
imageio-ffmpeg package instead (installed for Python 3.14). The same
binary will mux the audio track in the later audio step.

Run:  python encode_seq.py        (render_seq.bat calls this automatically)
"""
import glob
import os
import re
import subprocess
import sys

SC = os.path.dirname(os.path.abspath(__file__))
FRAMES = os.environ.get("METRO_FRAMES") or os.path.join(SC, "seq_frames")
FINAL = os.environ.get("METRO_FINAL") or os.path.join(SC, "metro_sequence.mp4")
# METRO_FPS: output frame rate (2026-12-19: Godot capture is 60 fps per the
# user; the Cycles pipeline was 24). Default stays 24 for the old kit.
FPS = os.environ.get("METRO_FPS", "24")

paths = sorted(glob.glob(os.path.join(FRAMES, "frame_*.png")))
if not paths:
    sys.exit("no frames in %s -- run render_seq.py first" % FRAMES)
nums = [int(re.search(r"frame_(\d+)\.png$", p).group(1)) for p in paths]
start, end = min(nums), max(nums)
if end - start + 1 != len(paths):
    print("ENCODE WARNING: %d frames but range %d..%d has gaps -- the video "
          "will be short/jerky; finish the render first"
          % (len(paths), start, end), flush=True)
print("ENCODE %d frames (%04d..%04d)" % (len(paths), start, end), flush=True)

# Mixed-resolution guard (added 2026-12-19): the cheap (720p) and
# full-quality (1080p) render bats SHARE seq_frames\, and render_seq.py
# skips frames that already exist -- so re-running render_parallel.bat
# after a cheap run would keep the 720p frames and append 1080p ones.
# ffmpeg's image2 demuxer needs a uniform frame size and would emit
# garbage. Fail loudly with the fix instead.
from PIL import Image
sizes = set()
for p in paths:
    with Image.open(p) as im:
        sizes.add(im.size)
    if len(sizes) > 1:
        sys.exit("ENCODE ERROR: seq_frames\\ contains mixed frame "
                 "resolutions %s -- the cheap and full-quality render "
                 "bats share this folder and skip existing frames. Clear "
                 "seq_frames\\ and re-render with ONE bat." % sorted(sizes))

import imageio_ffmpeg
exe = imageio_ffmpeg.get_ffmpeg_exe()
print("ENCODE using %s" % exe, flush=True)

# Optional cheap-pipeline post steps (knobs set by render_cheap.bat):
#   METRO_UPSCALE=1920  lanczos-upscale rendered frames to this width
#                       (render at 720p, deliver 1080p -- ~2x faster render)
#   METRO_GRAIN=1       subtle temporal film grain -- masks any denoiser
#                       smearing from the low sample count, suits the genre
tf = []
up = os.environ.get("METRO_UPSCALE", "")
if up:
    tf.append("scale=%d:-2:flags=lanczos" % int(up))
if os.environ.get("METRO_GRAIN", "0") == "1":
    tf.append("noise=alls=5:allf=t+u")

cmd = [exe, "-y",
       "-framerate", FPS, "-start_number", str(start),
       "-i", os.path.join(FRAMES, "frame_%04d.png")]
if tf:
    cmd += ["-vf", ",".join(tf)]
# ---- encode settings: MEASURED, not guessed (2026-12-20) -------------------
# The old default (libx264 crf 17 slow) delivered 79.3 MiB at ~10.2 Mbps --
# archive quality, far past what the eye can see. Scored against the LOSSLESS
# source frames with full-file VMAF (all 3825 frames, no seeking, so the
# comparison is frame-exact):
#
#   libx264 crf 17 slow  ->  79.3 MiB, VMAF 97.97   (old default)
#   libx264 crf 19 slow  ->  60.0 MiB, VMAF 96.97   (-24%, -1.0 VMAF)
#   libx265 crf 20 slow  ->  37.3 MiB, VMAF 97.51   (-53%, -0.46 VMAF) <- chosen
#
# x265 crf 20 slow is BOTH smaller and better than the x264 crf 19 option, so
# there is no reason to prefer x264 unless the file must play somewhere without
# an HEVC decoder -- then use METRO_CODEC=libx264 METRO_CRF=19.
#
# Two findings worth not re-learning the hard way:
#   * PRESETS ARE NOT THE LEVER. preset "slower" gained 0.2% and "-tune film"
#     made the file BIGGER (11.19 vs 10.75 MB on a test segment). CRF and codec
#     are the whole story -- don't spend time tuning presets.
#   * x265 preset "medium" is a TRAP. It saves more (-64%) but costs ~2 VMAF,
#     a real loss. Keep "slow".
# HEVC caveat: it will not play everywhere -- older devices, some browsers and
# some editing software need the HEVC codec installed. The user chose it
# deliberately on 2026-12-20 after being shown that trade.
CODEC = os.environ.get("METRO_CODEC", "libx265")
CRF = os.environ.get("METRO_CRF", "20")
PRESET = os.environ.get("METRO_PRESET", "slow")

cmd += ["-c:v", CODEC, "-preset", PRESET, "-crf", CRF,
        "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
if CODEC == "libx265":
    cmd += ["-x265-params", "log-level=error"]   # silence its banner spam
cmd += [FINAL]
print("ENCODE %s crf=%s preset=%s" % (CODEC, CRF, PRESET), flush=True)
r = subprocess.run(cmd, capture_output=True, text=True)
if r.returncode != 0 or not os.path.exists(FINAL):
    sys.stdout.write((r.stderr or "")[-3000:])
    sys.exit("ENCODE FAILED rc=%s" % r.returncode)
print("ENCODE DONE -> %s (%.1f MB)"
      % (FINAL, os.path.getsize(FINAL) / 1e6), flush=True)