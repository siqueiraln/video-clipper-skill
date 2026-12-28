"""Check (and optionally install) everything the skill needs, and prepare the Remotion workspace.

Usage:
  python setup.py                 # report what's there / missing; refresh the workspace's source files
  python setup.py --install       # also pip-install missing Python packages and run npm install
  python setup.py --install --with-whisper --with-youtube

The workspace lives in ~/.video-clipper/workspace (override with the VIDEO_CLIPPER_HOME env var).
"""
import argparse
import hashlib
import importlib
import shutil
import subprocess
import sys
import urllib.request

from common import FACE_MODEL, HOME, PUBLIC, RUNS, SKILL_DIR, WORKSPACE, utf8

REQUIRED = {  # import name -> pip spec
    "yt_dlp": "yt-dlp",
    "cv2": "opencv-python-headless>=4.8,<5",  # 4.8 is the first that loads the 2023mar YuNet model
    "numpy": "numpy",
}
# YuNet face detector from the official OpenCV Zoo (MIT license, Shiqi Yu), checked after the download
FACE_MODEL_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_detection_yunet/"
                  "face_detection_yunet_2023mar.onnx")
FACE_MODEL_SHA256 = "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"
WHISPER = {"faster_whisper": "faster-whisper", "av": "av<19"}  # faster-whisper 1.2.1 fails with PyAV 19
YOUTUBE = {
    "googleapiclient": "google-api-python-client",
    "google_auth_oauthlib": "google-auth-oauthlib",
    "google_auth_httplib2": "google-auth-httplib2",
}


def has_module(name):
    try:
        mod = importlib.import_module(name)
    except Exception:
        return False
    if name == "cv2":
        return hasattr(mod, "FaceDetectorYN")
    return True


def pip_install(specs):
    if specs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *specs], check=False)


def face_model(install):
    """True when the face detection model is in place and is the exact official file."""
    good = lambda data: hashlib.sha256(data).hexdigest() == FACE_MODEL_SHA256
    if FACE_MODEL.exists() and good(FACE_MODEL.read_bytes()):
        return True
    if not install:
        return False
    try:
        with urllib.request.urlopen(FACE_MODEL_URL, timeout=60) as r:
            data = r.read()
    except OSError as e:
        print(f"  downloading the face detection model failed: {e}")
        return False
    if not good(data):
        print("  the downloaded face detection model is not the expected file (checksum differs): not installed")
        return False
    FACE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    FACE_MODEL.write_bytes(data)
    return True


def sync_workspace(install):
    tpl = SKILL_DIR / "template"
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    for sub in ("source", "assets"):
        (PUBLIC / sub).mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    for f in tpl.rglob("*"):
        if f.is_file():
            dest = WORKSPACE / f.relative_to(tpl)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
    pkg_hash = hashlib.sha1((tpl / "package.json").read_bytes()).hexdigest()
    stamp = WORKSPACE / ".installed"
    installed = (WORKSPACE / "node_modules").exists() and stamp.exists() and stamp.read_text() == pkg_hash
    if not installed and install:
        npm = shutil.which("npm")
        if not npm:
            print("  npm not found: install Node.js 18+ first")
            return False
        print("  running npm install in the workspace (one time, a few minutes)...", flush=True)
        r = subprocess.run([npm, "install", "--no-audit", "--no-fund"], cwd=WORKSPACE)
        if r.returncode == 0:
            installed = bundle_check()
            if installed:
                stamp.write_text(pkg_hash)
    return installed


def bundle_check():
    """Bundle the workspace once to prove the install works (npm warnings about install scripts are harmless
    when this passes)."""
    npx = shutil.which("npx")
    out = "build/_setup_check"
    print("  checking that the renderer bundles...", flush=True)
    r = subprocess.run([npx, "remotion", "bundle", "src/index.ts", f"--out-dir={out}"], cwd=WORKSPACE,
                       capture_output=True, text=True) if npx else None
    shutil.rmtree(WORKSPACE / out, ignore_errors=True)
    build = WORKSPACE / "build"
    if build.exists() and not any(build.iterdir()):
        build.rmdir()
    if r is None or r.returncode != 0:
        print("  the Remotion bundle failed:\n" + ((r.stdout + r.stderr)[-2000:] if r else "npx not found"))
        return False
    return True


def main():
    utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", action="store_true")
    ap.add_argument("--with-whisper", action="store_true")
    ap.add_argument("--with-youtube", action="store_true")
    a = ap.parse_args()

    rows = []
    for tool in ("ffmpeg", "ffprobe", "node", "npm", "npx"):
        rows.append((tool, bool(shutil.which(tool)), "required"))

    groups = [(REQUIRED, "required")]
    if a.with_whisper or a.install:
        groups.append((WHISPER, "optional: transcribe videos without subtitles"))
    if a.with_youtube or a.install:
        groups.append((YOUTUBE, "optional: upload to YouTube"))
    for group, why in groups:
        missing = [spec for name, spec in group.items() if not has_module(name)]
        if a.install and missing and (group is REQUIRED or a.with_whisper and group is WHISPER
                                      or a.with_youtube and group is YOUTUBE):
            pip_install(missing)
        for name, spec in group.items():
            rows.append((spec, has_module(name), why))

    rows.append((f"YuNet face model ({FACE_MODEL})", face_model(a.install), "required"))
    ws_ok = sync_workspace(a.install)
    rows.append((f"Remotion workspace ({WORKSPACE})", ws_ok, "required"))

    print("\nvideo-clipper setup")
    for name, ok, why in rows:
        print(f"  [{'ok' if ok else '--'}] {name}  ({why})")
    missing_required = [n for n, ok, why in rows if not ok and why == "required"]
    if missing_required:
        print("\nMissing required pieces:", ", ".join(missing_required))
        print("Run: python setup.py --install   (ffmpeg / Node.js must be installed separately)")
        sys.exit(1)
    print(f"\nReady. Working files go to {HOME}")


if __name__ == "__main__":
    main()
