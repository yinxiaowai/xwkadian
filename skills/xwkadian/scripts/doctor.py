"""Read-only install check. No album, account, recording, model or network needed."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[1]


def check():
    if sys.version_info < (3, 10):
        raise SystemExit("Python 3.10+ required")
    try:
        import cv2
        import numpy
        import PIL
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(f"{exc}. Install {ROOT / 'requirements.txt'} in a virtual environment.") from exc
    print(f"Python {sys.version.split()[0]} | NumPy {numpy.__version__} | OpenCV {cv2.__version__} | Pillow {PIL.__version__}")
    for tool in ("ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            raise SystemExit(f"Install FFmpeg with ffprobe and libx264, then add {tool} to PATH.")
    files = json.loads((ROOT / "integrity.json").read_text(encoding="utf8"))
    for name, digest in files.items():
        f = ROOT / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            raise SystemExit(f"Reinstall the complete Skill. Missing or changed file: {name}")
    from offline import endcard
    from timing import END, ONSETS
    if len(ONSETS) != 59 or END != 426:
        raise SystemExit("Check the beat map.")
    with tempfile.TemporaryDirectory() as d:
        cover = Path(d) / "font.png"
        endcard("山河中国", "", cover)
        with Image.open(cover) as image:
            if image.size != (1920, 1080) or not image.getbbox():
                raise SystemExit("Title render failed")
        video = Path(d) / "probe.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(cover),
                        "-vf", "scale=320:180,format=yuv420p", "-c:v", "libx264",
                        "-an", "-frames:v", "1", str(video)], check=True)
        subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name",
                        "-of", "compact", str(video)], check=True)
    print(f"OK | {len(files)} files | offline titles | H.264 | {len(ONSETS)} cues | 426 frames")
    print("Ready for user audio. No music or demo video bundled.")


if __name__ == "__main__":
    check()
