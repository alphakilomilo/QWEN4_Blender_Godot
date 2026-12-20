"""Mux the audio bed into the rendered video.

Run this AFTER the frame render + encode (render_parallel.bat / render_seq.bat
produce seq_frames\\ then metro_sequence.mp4). Combines:
    metro_sequence.mp4  (video, stream-copied -- no re-encode)
    metro_audio.wav     (the beat-synced bed)
 -> metro_final.mp4     (H.264 + AAC)

Uses imageio-ffmpeg's bundled binary (Blender 5.2's own FFMPEG output is broken,
so everything here goes through this one). -shortest trims to the shorter input
so a length mismatch can't leave a silent tail.
"""
import os, re, sys, subprocess, imageio_ffmpeg

SC = os.path.dirname(os.path.abspath(__file__))
ff = imageio_ffmpeg.get_ffmpeg_exe()
vid = os.path.join(SC, "metro_sequence.mp4")
aud = os.path.join(SC, "metro_audio.wav")
out = os.path.join(SC, "metro_final.mp4")

# Bitrate is a knob (user 2026-12-18: "can we use 128 or 256 as well"):
#   py mux_audio.py          -> 256k (default; transparent for this mix)
#   py mux_audio.py 128      -> 128k (smallest; static/squeal HF gets watery)
#   py mux_audio.py 320      -> 320k (maximum LC-AAC stereo)
bitrate = sys.argv[1] if len(sys.argv) > 1 else "256"
if not re.fullmatch(r"\d{3}", bitrate):
    raise SystemExit("bitrate must be 3 digits (128/192/256/320), got %r" % bitrate)
bitrate += "k"

for p in (vid, aud):
    if not os.path.exists(p):
        raise SystemExit("MISSING input: %s\n(render + encode first)" % p)

print("ffmpeg:", ff, "| audio bitrate:", bitrate)
subprocess.run([ff, "-y", "-i", vid, "-i", aud,
                "-c:v", "copy", "-c:a", "aac", "-b:a", bitrate,
                "-shortest", out], check=True)
print("muxed ->", out)