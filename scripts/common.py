"""Shared helpers for the video-clipper scripts."""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parent.parent
HOME = Path(os.environ.get("VIDEO_CLIPPER_HOME", Path.home() / ".video-clipper"))
WORKSPACE = HOME / "workspace"          # Remotion project (made by setup.py)
PUBLIC = WORKSPACE / "public"           # everything a clip plays must live under here
RUNS = HOME / "runs"                    # per-video working files (transcripts, shots, clip data)
FACE_MODEL = HOME / "models" / "face_detection_yunet_2023mar.onnx"  # YuNet, downloaded by setup.py


def utf8():
    """Windows consoles default to cp1252; Hindi and emoji would crash print()."""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text(encoding="utf-8"))


def save_json(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")


def slug(text, n=40):
    s = re.sub(r"[^a-zA-Z0-9]+", "-", str(text)).strip("-").lower()
    return s[:n].strip("-") or "clip"


DATA_DIR = "_data"  # inside each video's output folder: post files, check sheets, render results


def safe_name(text, n=80):
    """A readable file/folder name from a title: keeps letters (any script), digits, spaces and plain punctuation;
    drops emoji and the characters Windows/macOS forbid in names."""
    import unicodedata
    t = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", str(text))
    t = re.sub(r"\s*(\.{2,}|…)\s*", " ", t)  # "INCREDIBLE.." / "wait…" read badly in a file name
    t = "".join(ch for ch in t if ord(ch) <= 0xFFFF and unicodedata.category(ch) not in ("So", "Sk", "Cs", "Co")
                and ch not in "️‍")
    t = re.sub(r"\s+", " ", t).strip().rstrip(". ")
    return t[:n].rstrip(". ") or "clip"


def video_folder(info):
    """Output folder name for a source video: 'Title (Channel)'."""
    title = info.get("title") or info.get("id") or "video"
    who = info.get("channel") or info.get("uploader")
    return safe_name(f"{title} ({who})" if who else title, 90)


def output_size(settings):
    """(width, height) of the finished clip from orientation + resolution (short side)."""
    r = int(settings.get("resolution", 1080) or 1080)
    o = settings.get("orientation", "vertical")
    even = lambda v: int(round(v / 2) * 2)
    if o == "horizontal":
        return even(r * 16 / 9), r
    if o == "square":
        return r, r
    if o == "portrait":
        return r, even(r * 5 / 4)
    return r, even(r * 16 / 9)


# clip_format: topic. Subject picture on top, title band in the middle, the person talking below.
TOPIC_BAND = (460 / 1920, 660 / 1920)  # where the band starts and ends, as a share of the height
TOPIC_END = 1800 / 1920  # the speaker's part fades to black here, under the app's description: a shorter part shows more
                         # of the shot, which is what leaves room for the captions under a close face
# what TikTok's own interface covers on a 1080x1920 screen: search bar, buttons, description
TOPIC_SAFE = {"top": 130, "left": 60, "right": 140, "bottom": 484}


TOPIC_FONT = 84  # largest caption size, px at 1080 wide


# topic_layout: full. The speaker fills the screen; the pictures and the title come up over the chest, under the eyes
TOPIC_CARD = (780 / 1920, 1240 / 1920)
TOPIC_INTRO = (1112 / 1920, 1254 / 1920)  # the title, for the first 3 seconds
TOPIC_CAPTION = 1330 / 1920


def topic_caption(w, h, font=TOPIC_FONT, full=False):
    """(centre, half height) of the topic format's captions: as low as the app's description allows, or a little
    higher with topic_layout: full, where nothing stands on top of the face."""
    scale = min(w, h) / 1080
    half = min(font, TOPIC_FONT) * scale * 0.6  # half a caption line, outline included
    if full:
        return h * TOPIC_CAPTION, half
    return h - TOPIC_SAFE["bottom"] * scale - half, half


def topic_boxes(w, h, full=False):
    """(picture, band, speaker) output rects of the topic format."""
    if full:
        rows = lambda span: [int(round(h * v / 2) * 2) for v in span]
        (p1, p2), (b1, b2) = rows(TOPIC_CARD), rows(TOPIC_INTRO)
        return [0, p1, w, p2 - p1], [0, b1, w, b2 - b1], [0, 0, w, h]
    y1, y2 = (int(round(h * v / 2) * 2) for v in TOPIC_BAND)
    y3 = int(round(h * TOPIC_END / 2) * 2)
    return [0, 0, w, y1], [0, y1, w, y2 - y1], [0, y2, w, y3 - y2]


def need(cmd):
    path = shutil.which(cmd)
    if not path:
        sys.exit(f"'{cmd}' was not found on PATH. Run scripts/setup.py to see what's missing.")
    return path


def run(cmd, **kw):
    """Run a command, echoing it; raise with its output on failure."""
    print("$ " + " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run([str(c) for c in cmd], **kw)
    if res.returncode != 0:
        sys.exit(f"command failed ({res.returncode}): {cmd[0]}")
    return res


def probe(path):
    """Basic stream info via ffprobe."""
    out = subprocess.run(
        [need("ffprobe"), "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate:format=duration", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    v = next((s for s in d.get("streams", []) if s.get("codec_type") == "video"), {})
    a = any(s.get("codec_type") == "audio" for s in d.get("streams", []))
    fps = v.get("r_frame_rate", "0/1")
    num, den = (fps.split("/") + ["1"])[:2]
    return {
        "width": v.get("width"), "height": v.get("height"),
        "fps": (float(num) / float(den)) if float(den) else 0.0,
        "duration": float(d.get("format", {}).get("duration", 0) or 0),
        "audio": a,
    }


def fmt_time(sec):
    sec = max(0, sec)
    h, rem = divmod(int(sec), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_time(text):
    """'1:02:03.5', '12:30', '754.2' -> seconds."""
    parts = [float(p) for p in str(text).strip().split(":")]
    sec = 0.0
    for p in parts:
        sec = sec * 60 + p
    return sec
