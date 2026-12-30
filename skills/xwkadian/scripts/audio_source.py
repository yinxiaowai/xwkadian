"""Validation of a local audio selection. No track bundled or fetched."""
import json
from pathlib import Path
import subprocess as sp

ASSETS = Path(__file__).resolve().parents[1] / "assets"
ORIGINAL_PACKETS = "36a7cd7e670a09955dea3f6218bf93822e7aab6f349357468f8be278f19c79f7"


def streams(path):
    return json.loads(sp.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)
    ]))["streams"]


def packet_signature(path):
    return sp.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
        "-c:a", "copy", "-f", "hash", "-hash", "SHA256", "-"
    ]).decode().strip()


def check_track(path, *, allow_aligned=False):
    tracks = [s for s in streams(path) if s["codec_type"] == "audio"]
    if len(tracks) != 1:
        raise ValueError("需要一条音轨")
    audio = tracks[0]
    sig = packet_signature(path)
    exact = sig == "SHA256=" + ORIGINAL_PACKETS
    if not exact and not allow_aligned:
        raise ValueError("音频包与参考原轨不同。请根据实际音乐分析。")
    if (audio["codec_name"] != "aac" or abs(float(audio["start_time"])) > 1/44100
            or abs(float(audio["duration"]) - 14.2) > .045):
        raise ValueError("音轨起点、格式或长度不适合默认拍表")
    if exact and (int(audio["nb_frames"]) != 309 or audio["sample_rate"] != "44100"
                  or audio["channels"] != 2 or abs(float(audio["duration"]) - 14.209002) > .0001):
        raise ValueError("参考原轨参数异常")
    return sig, exact


def verify_original(path):
    _, exact = check_track(path, allow_aligned=True)
    if not exact:
        from beatcheck import attacks
        attacks(path,strict=True)
    print("原轨匹配，309 个 AAC 包与参考一致。" if exact else "音轨与 59 处预置节拍吻合，非逐包相同。")
