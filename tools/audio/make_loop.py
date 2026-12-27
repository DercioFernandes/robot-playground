"""Turn a CC0 ambience recording into a small seamless loop for the web.

usage: uv run --project tools/model-prep python tools/audio/make_loop.py IN OUT.mp3 [--seconds 45] [--start 0] [--lufs -24]

Steps: decode (ffmpeg) -> mono 32 kHz -> pick a window -> loudness-normalise (RMS to a target)
-> crossfade the last 2.5 s into the first 2.5 s so the loop point is inaudible -> mono MP3 64 kbps.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

SR = 32000
FFMPEG = "ffmpeg"


def decode(path: Path) -> np.ndarray:
  raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"],
                       check=True, capture_output=True).stdout
  return np.frombuffer(raw, np.int16).astype(np.float32) / 32768.0


def main() -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("inp", type=Path)
  ap.add_argument("out", type=Path)
  ap.add_argument("--seconds", type=float, default=45.0)
  ap.add_argument("--start", type=float, default=0.0)
  ap.add_argument("--rms-db", type=float, default=-24.0, help="target RMS in dBFS")
  ap.add_argument("--fade", type=float, default=2.5)
  a = ap.parse_args()

  x = decode(a.inp)
  s0 = int(a.start * SR)
  n = int((a.seconds + a.fade) * SR)
  x = x[s0:s0 + n]
  if len(x) < int(8 * SR):
    print(f"too short: {len(x) / SR:.1f}s", file=sys.stderr)
    return 1
  x = x - x.mean()
  rms = float(np.sqrt(np.mean(x * x))) or 1e-9
  x = x * (10 ** (a.rms_db / 20) / rms)
  f = int(a.fade * SR)
  head, body, tail = x[:f], x[f:-f], x[-f:]
  t = np.linspace(0, np.pi / 2, f, dtype=np.float32)
  # equal-power crossfade: the tail fades out over the head fading in, placed at the start
  seam = tail * np.cos(t) + head * np.sin(t)
  y = np.concatenate([seam, body])
  peak = float(np.abs(y).max())
  if peak > 0.89:
    y *= 0.89 / peak
  pcm = (y * 32767).astype(np.int16)
  with tempfile.TemporaryDirectory() as td:
    w = Path(td) / "loop.wav"
    with wave.open(str(w), "wb") as wf:
      wf.setnchannels(1)
      wf.setsampwidth(2)
      wf.setframerate(SR)
      wf.writeframes(pcm.tobytes())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(w), "-codec:a", "libmp3lame", "-b:a", "64k", str(a.out)], check=True)
  print(f"{a.out}: {len(y) / SR:.1f}s, {a.out.stat().st_size / 1024:.0f} KB")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
