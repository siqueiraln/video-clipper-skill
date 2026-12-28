"""Combine timed words, the shot layout and the settings into one clip data file for rendering.

Usage:
  python build_clip.py --run RUN_DIR --shots shots_1.json --start 1100.25 --end 1158.9 --id 1 \
      --title "Clip title" --settings run_settings.json --out clip_1.json \
      [--captions captions_1.tokens.txt | captions_1.phrases.txt] [--emphasis "word,another"] \
      [--image subject.jpg [--image-focus "50% 30%"] [--image-full 50.6-51.7] [--edit edit.json]]  (clip_format: topic)
  python build_clip.py --run RUN_DIR --start 1100.25 --end 1158.9 --list-words
      prints the exact words a tokens file must match, one per line (time, word)

--id is the clip's rank (1 = best); the file name number comes from it. Use --rank if the id isn't a number.

Captions come from one of three places:
  (none)          the transcript's own words (fillers/stutters dropped if remove_fillers is on)
  *.tokens.txt    one caption word per line, matched 1:1 with the transcript's words in the range.
                  Use it to rewrite words while keeping their exact timing (Hinglish, fixing mishearings).
                  "-" = show nothing for that word; "*word" = emphasise it.
  *.phrases.txt   "start-end | text" per line (times in seconds or mm:ss of the ORIGINAL video).
                  Use it for translations, where words don't map 1:1; words are spread across each phrase.
"""
import argparse
import hashlib
import math
import re
import shutil
import sys
from pathlib import Path

import edit
from common import (PUBLIC, TOPIC_FONT, TOPIC_SAFE, load_json, parse_time, save_json, topic_boxes, topic_caption,
                    utf8)

WINDOW_SLACK = 0.05  # a word starting this much before the clip start still belongs to it
FILLERS = {"um", "uh", "umm", "uhh", "uhm", "er", "erm", "ah", "hmm", "mm", "mhm"}
# "um" is a filler in English and the word "a / one" in Portuguese
FILLERS_BY_LANGUAGE = {"pt": {"hum", "hmm", "hm", "ãh", "ahn", "ãhn", "uh", "uhh", "uhm", "éé", "ééé"}}
# in these languages only a repeated linking word is a stutter ("eu eu", "que que"); "já já", "muito muito" and
# "10 10" are said on purpose. Any other language drops every repeated word.
STUTTERS_BY_LANGUAGE = {"pt": {"eu", "que", "de", "e", "o", "a", "os", "as", "um", "uma", "do", "da", "no", "na", "em",
                               "com", "pra", "para", "por", "se", "é", "ele", "ela", "você", "mas"}}
MARKERS = {"हंसी": "laughs", "संगीत": "music", "तालियां": "applause", "हँसी": "laughs"}
SCHEMES = {"fire": "#FF2D2D", "gold": "#FFD60A", "neon": "#39FF14", "ice": "#4CC9F0", "mono": "#FFFFFF"}


def bare(w):
    return re.sub(r"[^\w']+", "", w.lower())


# censor: words masked in captions (and beeped with censor: bleep), plus anything written masked in a tokens or
# phrases file ("b***d"). Prefixes catch the usual forms ("fucking", "shitty").
SWEAR_PREFIXES = ("fuck", "motherfuck", "shit", "bullshit", "bitch", "asshole", "bastard", "cunt", "nigg",
                  "faggot", "retard", "chutiy", "bhenchod", "behenchod", "bhosd", "madarchod", "maderchod",
                  "चूतिय", "भेनचोद", "बहनचोद", "मादरचोद", "भोसड")
SWEAR_WORDS = {"dick", "dickhead", "pussy", "cock", "slut", "whore", "gaand", "gandu", "lund", "lauda", "lavda",
               "loda", "randi", "गांड", "गांडू", "लौड़ा", "लंड", "रंडी"}


def norm(w):
    """Lower-case with punctuation removed, keeping Devanagari vowel signs (a plain \\w pattern drops them)."""
    return re.sub(r"[^\wऀ-ॿ']+", "", w.lower())


def is_swear(w):
    n = norm(w)
    return bool(n) and (n in SWEAR_WORDS or n.startswith(SWEAR_PREFIXES))


def is_masked(w):
    """b***d, or "****" (a swear the platform's captions hid)."""
    return bool(re.search(r"\w\*+", w) or re.fullmatch(r"\W*\*{3,}\W*", w))


def mask(w):
    """f**k, f*****g: first and last letter kept, punctuation kept."""
    m = re.match(r"^(\W*)(.*?)(\W*)$", w)
    lead, core, trail = m.groups() if m else ("", w, "")
    if len(core) <= 2:
        return lead + core[:1] + "*" * (len(core) - 1) + trail
    return lead + core[0] + "*" * (len(core) - 2) + core[-1] + trail


def emphasis_of(token):
    """'*word' = emphasise word. A token that is all asterisks ('****', a hidden swear) is a word, not a marker."""
    if token.startswith("*") and token.strip("*"):
        return token[1:], True
    return token, False


def spoken_in(words, start, end):
    """The transcript words a clip covers (markers like [Laughter] excluded). Tokens files match these 1:1."""
    return [w for w in words if start - WINDOW_SLACK <= w["t"] < end and not w.get("m")]


def cut_words(words, start, end):
    """A warning for each end of the clip that falls inside a word."""
    out = []
    for name, x in (("--start", start), ("--end", end)):
        for w in words:
            if not w.get("m") and w["t"] + 0.03 < x < w["e"] - 0.03:
                out.append(f"{name} {x:.2f} cuts the word \"{w['w']}\" ({w['t']:.2f}-{w['e']:.2f}): move it, or fix the "
                           "word's time in words.json if the sound is really somewhere else")
    return out


def asset(path, required=None):
    """Copy a file the clip uses (logo, music) under the workspace's public/ folder. `required` names the setting that
    asked for it: a missing file then stops the run."""
    if not path or path is True or str(path).strip().lower() in ("off", "none", "auto"):
        return None
    src = Path(str(path)).expanduser()
    if required == "images" and src.is_dir():
        return frames_folder(src)
    if required and not src.is_file():
        sys.exit(f"{required}: {src} not found. Fix the path or set it to off.")
    if not src.exists():
        print(f"warning: {src} not found, skipping", file=sys.stderr)
        return None
    # named by content, so two clips can each use their own "photo.jpg"
    dest = PUBLIC / "assets" / f"{hashlib.sha1(src.read_bytes()).hexdigest()[:10]}{src.suffix.lower()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        shutil.copy2(src, dest)
    return f"assets/{dest.name}"


def frames_folder(src):
    """Copy a folder of .png frames as 0001.png, 0002.png... -> (its place under public/, how many)."""
    files = sorted(src.glob("*.png"), key=lambda f: [int(n) for n in re.findall(r"\d+", f.stem)])
    if not files:
        sys.exit(f"images: no .png frames in {src}")
    name = hashlib.sha1(b"".join(hashlib.sha1(f.read_bytes()).digest() for f in files)).hexdigest()[:10]
    dest = PUBLIC / "assets" / name
    if len(list(dest.glob("*.png"))) != len(files):
        dest.mkdir(parents=True, exist_ok=True)
        for i, f in enumerate(files, 1):
            shutil.copy2(f, dest / f"{i:04d}.png")
    return f"assets/{name}", len(files)


def caption_words(words, start, end, captions, s, emphasis, language=""):
    code = (language or "").lower().split("-")[0]
    fillers, stutters = FILLERS_BY_LANGUAGE.get(code, FILLERS), STUTTERS_BY_LANGUAGE.get(code)
    window = [w for w in words if start - WINDOW_SLACK <= w["t"] < end]
    spoken = spoken_in(words, start, end)
    toks = []
    if captions and captions.endswith(".phrases.txt"):
        for line in Path(captions).read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            span, _, text = line.partition("|")
            a, b = [parse_time(x) for x in re.split(r"\s*-\s*(?=\d)", span.strip(), maxsplit=1)]
            parts = text.split()
            total = sum(len(p) + 1 for p in parts) or 1
            acc = 0
            for p in parts:
                t = a + (b - a) * acc / total
                acc += len(p) + 1
                w, emph = emphasis_of(p)
                toks.append({"t": t, "e": a + (b - a) * acc / total, "w": w, "emph": emph})
    elif captions:
        lines = [l.strip() for l in Path(captions).read_text(encoding="utf-8").splitlines() if l.strip()]
        lines = [l for l in lines if not l.startswith("#")]
        if len(lines) != len(spoken):
            for i in range(max(len(lines), len(spoken))):
                a = spoken[i]["w"] if i < len(spoken) else "-"
                b = lines[i] if i < len(lines) else "-"
                print(f"{i:4d} {spoken[i]['t'] if i < len(spoken) else 0:9.2f}  {a:20s} {b}")
            sys.exit(f"caption file has {len(lines)} lines but the range has {len(spoken)} words: "
                     "fix the lines where the two columns drift apart")
        for w, l in zip(spoken, lines):
            if l != "-":
                text, emph = emphasis_of(l)
                toks.append({"t": w["t"], "e": w["e"], "w": text, "emph": emph})
    else:
        prev = None
        for w in spoken:
            b = bare(w["w"])
            repeated = b and b == prev and (stutters is None or b in stutters)
            prev = None if stutters is not None and w["w"][-1:] in ",.!?" else b  # "é, é" is said on purpose
            if s.get("remove_fillers", True) and (b in fillers or repeated):
                continue
            toks.append({"t": w["t"], "e": w["e"], "w": w["w"], "emph": False})
    if toks and toks[0]["w"][:1].islower():  # a clip often starts mid-sentence in the source
        toks[0]["w"] = toks[0]["w"][0].upper() + toks[0]["w"][1:]
    emph = {bare(e) for e in emphasis.split(",") if e.strip()} if emphasis else set()
    for t in toks:
        if bare(t["w"]) in emph:
            t["emph"] = True
    bleeps = []
    if s.get("censor") in ("mask", "bleep"):
        for t in toks:
            if is_masked(t["w"]) or is_swear(t["w"]):
                t["w"] = t["w"] if is_masked(t["w"]) else mask(t["w"])
                # the word's own sound only: its end time can include the pause after it
                bleeps.append([round((t["t"] - start - 0.03) * 1000), round((min(t["e"], t["t"] + 0.7) - start) * 1000)])
    if s.get("censor") != "bleep":
        bleeps = []
    markers = []
    if s.get("captions_when_silent") == "describe":
        for w in window:
            if w.get("m") and all(abs(w["t"] - t["t"]) > 0.6 for t in toks):
                inner = w["w"].strip("[] ")
                markers.append({"t": w["t"], "w": f"[{MARKERS.get(inner, inner.lower())}]"})
    return toks, markers, [[max(a, 0), b] for a, b in bleeps if b > 0]


def paginate(toks, markers, s, start):
    style = s.get("caption_style", "karaoke")
    if style == "auto":
        style = "karaoke"
    if style == "none":
        return []
    per = {"pop": 1, "line": 7}.get(style, int(s.get("words_per_caption", 3) or 3))
    max_chars = {"pop": 99, "line": 34}.get(style, int(s.get("max_caption_chars", 16) or 16))
    gap_break = 0.6 if style == "line" else 0.35
    pages, cur = [], []
    for t in toks:
        if cur:
            chars = sum(len(x["w"]) + 1 for x in cur) + len(t["w"])
            last = re.sub(r"[^\w.,?!]+$", "", cur[-1]["w"])[-1:]  # "khatam! 💀" still ends a sentence
            if (len(cur) >= per or chars > max_chars or t["t"] - cur[-1]["e"] > gap_break
                    or t.get("brk") or last in (".", "?", "!") or (style != "line" and last == ",")):
                pages.append(cur)
                cur = []
        cur.append(t)
    if cur:
        pages.append(cur)
    ms = lambda sec: round((sec - start) * 1000)
    out = []
    for p in pages:
        out.append({"startMs": ms(p[0]["t"]), "endMs": ms(p[-1]["e"]) + 250,
                    "words": [{"text": w["w"], "startMs": ms(w["t"]), "endMs": ms(w["e"]),
                               **({"emph": True} if w.get("emph") else {})} for w in p]})
    for m in markers:
        out.append({"startMs": ms(m["t"]), "endMs": ms(m["t"]) + 1200, "marker": True,
                    "words": [{"text": m["w"], "startMs": ms(m["t"]), "endMs": ms(m["t"]) + 1200}]})
    out.sort(key=lambda p: p["startMs"])
    for a, b in zip(out, out[1:]):
        # stay up at least 0.3 s, but never past the next caption's start (that would make the next one lag)
        a["endMs"] = min(max(a["endMs"], a["startMs"] + 300), b["startMs"])
    return [p for p in out if p["endMs"] > 0]


def caption_y(panels, faces, s, out_w, out_h):
    """caption_position: auto. Start from the default spot of a shot (the line between split views, or 80% down)
    and move to the first alternative that doesn't cover any of `faces`."""
    portrait = out_h > out_w
    scale = min(out_w, out_h) / 1080
    ys = [p["box"][1] + p["box"][3] for p in panels if p["box"][1] + p["box"][3] < out_h - 1]
    seam = min(ys, key=lambda y: abs(y - out_h / 2)) if (ys and portrait and len(panels) > 1) else None
    default = seam if seam is not None else out_h * (0.8 if portrait else 0.84)
    half = float(s.get("font_size", 108) or 108) * scale * 0.6  # half a caption line (outline included)
    title_top = s.get("title", True) and s.get("title_position", "top") == "top"
    cands = [default, out_h * 0.8, out_h * 0.88, out_h * 0.66, out_h * (0.24 if title_top else 0.16)]

    def overlap(y):
        tot = 0.0
        for cx, cy, size in faces:
            # the detector's square runs from the forehead to just under the chin; keep a little margin
            top, bottom = cy - size * 0.6, cy + size * 0.55
            tot += max(0.0, min(y + half, bottom) - max(y - half, top))
        return tot

    best = min(range(len(cands)), key=lambda i: (overlap(cands[i]) > 0, overlap(cands[i]), i))
    return round(cands[best])


def place_topic_captions(pages, segs, s, out_w, out_h, fps, start):
    """The topic format has one spot for captions, right above the app's description: analyze_shots.py frames the
    speaker to leave it free. Returns a warning, with its time, for every caption that still touches a face."""
    y, half = topic_caption(out_w, out_h, float(s.get("font_size", 108) or 108), s.get("topic_layout") == "full")
    slack, out = half * 0.2, []
    for p in pages:
        p["y"] = round(y)
        t0, t1 = start + p["startMs"] / 1000, start + p["endMs"] / 1000
        hit = [f for x in segs for f in x.get("faces", [])
               if len(f) > 3 and t0 <= f[3] < t1 and f[1] + f[2] * 0.5 > y - half + slack
               and f[1] - f[2] * 0.5 < y + half]
        if len(hit) > 1:  # a single sample is detector noise
            deep = max(f[1] + f[2] * 0.5 for f in hit) - (y - half)
            out.append({"atMs": round((p["startMs"] + p["endMs"]) / 2), "text": " ".join(w["text"] for w in p["words"]),
                        "problem": f"caption {deep:.0f} px over a chin"})
    return out


def place_captions(pages, segs, s, out_w, out_h, fps):
    """One height per caption, held while it's on screen, so a caption that runs across a camera cut doesn't jump.
    It starts from the default spot of the shot the caption mostly sits in and avoids the faces of every shot it
    touches."""
    for p in pages:
        f0, f1 = p["startMs"] * fps / 1000, p["endMs"] * fps / 1000
        over = [(min(f1, x["to"]) - max(f0, x["from"]), i) for i, x in enumerate(segs)
                if min(f1, x["to"]) > max(f0, x["from"])]
        if not over:
            continue
        home = segs[max(over)[1]]
        faces = [f for _, i in over for f in segs[i].get("faces", [])]
        p["y"] = caption_y(home["panels"], faces, s, out_w, out_h)


def fade_of(s):
    """fade_ms. `auto` is short in the topic format: clips start and end on a word, and a long fade swallows it."""
    v = s.get("fade_ms", "auto")
    if v in (None, "", "auto"):
        return 40.0 if s.get("clip_format") == "topic" else 250.0
    return float(v or 0)


def text_mark(s):
    text = s.get("watermark_text")
    if not isinstance(text, str) or not text.strip():
        return {}
    place = s.get("watermark_text_position", "below_captions")
    if place not in ("below_captions", "middle", "bottom"):
        sys.exit(f"watermark_text_position: {place} is not below_captions, middle or bottom")
    return {"watermarkText": {"text": text.strip(), "position": place,
                              "opacity": min(max(float(s.get("watermark_text_opacity", 22)), 0), 100) / 100,
                              "size": float(s.get("watermark_text_size", 40))}}


def style_of(s):
    scheme = s.get("color_scheme", "fire")
    custom = s.get("custom_colors") or {}
    if scheme == "custom":
        text, active, outline = custom.get("text", "#FFFFFF"), custom.get("active", "#FF2D2D"), custom.get("outline", "#000000")
        glow = bool(custom.get("glow", True))
    else:
        text, active, outline = "#FFFFFF", SCHEMES.get(scheme, SCHEMES["fire"]), "#000000"
        glow = scheme != "mono"
    title_pos = s.get("title_position", "top")
    return {
        "captionStyle": {"auto": "karaoke"}.get(s.get("caption_style", "karaoke"), s.get("caption_style", "karaoke")),
        "textColor": text, "activeColor": active, "outlineColor": outline, "glow": glow,
        "monoGrow": scheme == "mono",
        "caseMode": s.get("caption_case", "as_spoken"),
        "captionPosition": s.get("caption_position", "auto"),
        "font": s.get("font", "Montserrat") or "Montserrat",
        "fontSize": float(s.get("font_size", 108) or 108),
        "titleShow": bool(s.get("title", True)),
        "titlePosition": title_pos if title_pos in ("top", "split", "bottom") else "top",
        "titleDuration": s.get("title_duration", "full"),
        "titleBg": custom.get("title_bg", "#FFFFFF"), "titleText": custom.get("title_text", "#111111"),
        "watermark": asset(s.get("watermark"), "watermark"),
        "watermarkPosition": s.get("watermark_position", "top_right"),
        **text_mark(s),
        **({"captionBounce": float(s["caption_bounce"]) / 100} if s.get("caption_bounce") else {}),
        "progressBar": bool(s.get("progress_bar", False)),
        "endCard": s.get("end_card") if isinstance(s.get("end_card"), str) and s.get("end_card") else None,
        "zoomOnStatic": bool(s.get("zoom_on_static", True)),
        "seamPx": float(s.get("seam_px", 8) or 0),
        "seamColor": s.get("seam_color", "#000000"),
        "backgroundFill": s.get("background_fill", "blur"),
        "fadeMs": fade_of(s),
        "music": asset(s.get("background_music")),
        "musicVolume": 0.08 if s.get("music_volume") == "auto" else float(s.get("music_volume", 0.08) or 0.08),
        **({"musicUnderDb": 22} if s.get("music_volume") == "auto" else {}),  # render.py measures both
    }


def picture_box(s, w, h):
    """topic_layout: full. Where the pictures come up: the wide strip, or a box of the shape in picture_aspect."""
    shape = str(s.get("picture_aspect", "auto") or "auto")
    if shape == "auto":
        return topic_boxes(w, h, True)[0]
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)", shape)
    if not m or not float(m.group(1)) or not float(m.group(2)):
        sys.exit(f"picture_aspect: {shape} is not auto or a shape such as \"1:1\"")
    bw = w * float(s.get("picture_width", 100)) / 100
    bh = bw * float(m.group(2)) / float(m.group(1))
    return [round((w - bw) / 2), round(h * float(s.get("picture_center", 50)) / 100 - bh / 2), round(bw), round(bh)]


def topic_of(s, image, focus, full, out_w, out_h):
    whole = s.get("topic_layout") == "full"
    picture, band, speaker = topic_boxes(out_w, out_h, whole)
    grow = float(s.get("picture_grow", 0) or 0) / 100 if whole else 0
    if whole:
        picture = picture_box(s, out_w, out_h)
    return {**({"layout": "full"} if whole else {}), **({"imageGrow": grow} if grow else {}),
            **({"noTitle": True} if whole and not s.get("title", True) else {}), "image": asset(image), "imageFocus": focus, "imageFull": full, "imageBox": picture, "bandBox": band,
            "speakerBox": speaker,
            **({"bottom": "blur"} if s.get("speaker_bottom") == "blur" else {}),
            "bandBg": s.get("band_bg") or "#D0021B", "bandText": s.get("band_text") or "#FFFFFF", "safe": dict(TOPIC_SAFE, left=120, right=120) if whole else TOPIC_SAFE}  # whole: captions in the middle


def main():
    utf8()
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--shots")
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--title", default="")
    ap.add_argument("--id", default="clip")
    ap.add_argument("--rank", type=int)
    ap.add_argument("--list-words", action="store_true")
    ap.add_argument("--settings")
    ap.add_argument("--captions")
    ap.add_argument("--emphasis", default="")
    ap.add_argument("--out")
    ap.add_argument("--image", help="clip_format: topic - picture of the subject, shown above the title band")
    ap.add_argument("--image-focus", default="50% 30%", help="which part of the picture to keep: \"x%% y%%\"")
    ap.add_argument("--edit", help="clip_format: topic - JSON file with the parts to play, pauses, pictures and zooms "
                                   "(references/editing.md)")
    ap.add_argument("--image-full", action="append", default=[], metavar="START-END",
                    help="the picture fills the screen behind the band for this stretch (times of the original video)")
    a = ap.parse_args()
    start, end = parse_time(a.start), parse_time(a.end)
    transcript = load_json(Path(a.run) / "words.json")
    words = transcript["words"]
    if a.list_words:
        for w in spoken_in(words, start, end):
            print(f"{w['t']:9.2f}  {w['w']}")
        return
    if not (a.shots and a.settings and a.out):
        sys.exit("--shots, --settings and --out are required (except with --list-words)")
    s = load_json(a.settings, {})
    shots = load_json(a.shots)

    topic = shots.get("format") == "topic"
    if topic != (s.get("clip_format") == "topic"):
        sys.exit("clip_format changed since the shots were analysed: run analyze_shots.py again")
    whole = topic and s.get("topic_layout", "band") == "full"
    if topic and whole != (shots.get("topicLayout") == "full"):
        sys.exit("topic_layout changed since the shots were analysed: run analyze_shots.py again")
    if topic and not (a.title.strip() and (whole or a.image and Path(a.image).expanduser().is_file())):
        sys.exit("clip_format: topic needs --title and --image (an existing picture file)")
    if whole and a.image_full:
        sys.exit("--image-full needs topic_layout: band")

    src_path = Path(shots["source"]["path"]).resolve()
    try:
        rel = src_path.relative_to(PUBLIC.resolve()).as_posix()
    except ValueError:
        sys.exit(f"{src_path} is not inside {PUBLIC}; fetch videos with fetch.py so Remotion can read them")
    offset = float(shots.get("offset", 0.0))
    src_fps = float(shots["source"]["fps"]) or 30
    fps_set = s.get("fps", "source")
    # a number is a cap: never invent frames (24 -> 30 stutters), only drop them (60 -> 30 renders twice as fast)
    fps = round(src_fps) if fps_set in ("source", None, "") else min(int(fps_set), round(src_fps))
    dur = round((end - start) * fps)

    first = round((start - offset) * fps)  # the clip really starts on this frame of the file, not exactly at `start`

    def frame_at(t):
        """The first output frame that shows what the source shows from t on (a cut must switch on that very frame)."""
        return math.ceil((t - offset) * fps - first - 0.05)

    cut = None
    if a.edit:
        if not topic:
            sys.exit("--edit works with clip_format: topic")
        plan, cut = edit.load(a.edit, load_json(a.edit), start, end, src_path, offset, fps)
        dur = cut.frames

    def segment(x, f0, f1, shift=0):
        """A shot on the clip's frames. `shift`: frames of the shot that play before f0 or were cut."""
        panels = []
        for p in x["panels"]:
            q = {"box": p["box"], "src": p["src"], "mode": p.get("mode", "cover")}
            if p.get("track"):
                seen, keys = set(), []
                for sec, kx, ky in p["track"]:
                    fr = round(sec * fps)
                    if fr not in seen:
                        seen.add(fr)
                        keys.append([fr - shift, kx, ky])
                q["track"] = keys
            panels.append(q)
        return {"from": f0, "to": f1, "layout": x["layout"], "panels": panels, "faces": x.get("faces") or []}

    def joined(found, f0, f1):
        """Shots in a row, with no hole between them, from f0 to f1."""
        if not found:
            sys.exit("no shots overlap the clip range: re-run analyze_shots.py for this range")
        found[0]["from"], found[-1]["to"] = f0, f1
        for x, y in zip(found, found[1:]):
            y["from"] = x["to"]
        return found

    segs = []
    if cut:
        for p in cut.pieces:
            found = []
            for x in shots["segments"]:
                f0, f1 = cut.frame_in(p, x["start"]), cut.frame_in(p, x["end"])
                if f1 > f0:
                    g = segment(x, f0, f1, max(p["first"] - math.ceil((x["start"] - offset) * fps - 0.05), 0))
                    g["faces"] = [[*f[:3], start + cut.sec(p, f[3])] for f in g["faces"]
                                  if len(f) > 3 and p["a"] <= f[3] < p["b"]]
                    found.append(g)
            for g in joined(found, p["at"], p["at"] + p["n"]):
                segs.append(dict(g, trim=p["first"] + g["from"] - p["at"]))
    else:
        for x in shots["segments"]:
            f0, f1 = max(frame_at(x["start"]), 0), min(frame_at(x["end"]), dur)
            if f1 > f0:
                segs.append(segment(x, f0, f1))
        joined(segs, 0, dur)

    for a0, b0 in cut.asked if cut else [(start, end)]:
        for warning in cut_words(words, a0, b0):
            print(f"warning: {warning}", file=sys.stderr)
    language = transcript.get("language")  # empty for a subtitle file with no language in its name
    if not language and s.get("spoken_language") not in (None, "", "auto"):
        language = str(s["spoken_language"])
    toks, markers, bleeps = caption_words(words, start, end, a.captions, s, a.emphasis, language)
    if cut:
        toks, markers = cut.words(toks, start), cut.words(markers, start)
        if toks:
            toks[0]["w"] = toks[0]["w"][:1].upper() + toks[0]["w"][1:]
        bleeps = [[round((w["t"] - start) * 1000), round((w["e"] - start) * 1000)] for w in cut.words(
            [{"t": start + x / 1000, "e": start + y / 1000} for x, y in bleeps], start)]
    pages = paginate(toks, markers, s, start)
    for j in [p["at"] * 1000 // fps for p in cut.pieces[1:]] if cut else []:
        for p in pages:  # a caption doesn't linger over what comes after a joint
            if p["words"][-1]["endMs"] <= j + 1 < p["endMs"] + 1:
                p["endMs"] = j
    out_w, out_h = shots["out"]["w"], shots["out"]["h"]
    touching, zoom, full, slow = [], [], [], []
    if topic:
        frames_of = lambda span: cut.spans(*edit.span(span)) if cut else [
            [frame_at(parse_time(t)) for t in re.split(r"\s*-\s*(?=\d)", span.strip(), maxsplit=1)]]
        full = [f for span in a.image_full for f in frames_of(span)]
        pictures = edit.images(plan, cut, asset, asset(a.image), a.image_focus) if cut else []
        if cut:
            y, half = topic_caption(out_w, out_h, float(s.get("font_size", 108) or 108), whole)
            zoom = edit.zooms(plan, cut, segs, topic_boxes(out_w, out_h, whole)[2], y - half, start)
            if whole and s.get("slow_push"):
                slow = edit.pushes(float(s["slow_push"]), segs, zoom, pictures, fps, start, out_h)
            edit.zoomed(segs, zoom, fps, start, slow)
            if whole and str(s.get("picture_aspect", "auto")) == "auto":
                edit.eyes_covered(pictures, segs, topic_boxes(out_w, out_h, whole)[0][1], fps, start)
            hidden = full + [[p["from"], p["to"]] for p in pictures if p["full"] and not p.get("over")]
            for x in segs:  # no face to cover while a picture fills the screen
                x["faces"] = [f for f in x["faces"] if not any(f0 <= (f[3] - start) * fps < f1 for f0, f1 in hidden)]
        touching = place_topic_captions(pages, segs, s, out_w, out_h, fps, start)
    elif s.get("caption_position", "auto") == "auto":
        place_captions(pages, segs, s, out_w, out_h, fps)
    for x in segs:
        x.pop("faces", None)
    m = re.search(r"\d+", a.id)
    rank = a.rank or (int(m.group()) if m else None)
    clip = {
        "id": a.id, "rank": rank, "title": a.title, "fps": fps, "width": out_w, "height": out_h,
        "src": rel, "sourceW": shots["source"]["w"], "sourceH": shots["source"]["h"],
        "startFrame": first, "durationInFrames": dur,
        "segments": segs, "pages": pages, "bleeps": bleeps, "style": style_of(s),
        "meta": {"start": start, "end": end},
    }
    if topic:
        clip["topic"] = topic_of(s, a.image, a.image_focus, full, out_w, out_h)
        if cut:
            clip["topic"].update(images=pictures, zooms=zoom, titleMarks=edit.highlighted(plan, a.title),
                                 bandHighlight=s.get("band_highlight") or "#FFD60A", **({"push": slow} if slow else {}))
        clip["warnings"] = touching
        if cut:
            clip["parts"] = [[p["first"], p["n"]] for p in cut.pieces]  # source frame, length in frames
            clip["sounds"] = edit.sounds(plan, cut, asset)
            if plan.get("cover") is not None:
                at = parse_time(plan["cover"])
                p = next((p for p in cut.pieces if p["a"] <= at < p["b"]), None)
                if p is None:
                    sys.exit(f"edit file: the cover at {at:.2f} falls in a part that doesn't play")
                clip["cover"] = min(cut.frame_in(p, at), p["at"] + p["n"] - 1)
        clip["style"].update(captionPosition="auto", fontSize=min(clip["style"]["fontSize"], TOPIC_FONT))
    save_json(a.out, clip)
    print(f"{a.id}: {dur / fps:.1f}s, {out_w}x{out_h}@{fps}, {len(segs)} shots, {len(pages)} caption groups"
          + (f", {len(bleeps)} bleeps" if bleeps else ""))
    for w in touching:
        print(f"warning: {'clip ' if cut else ''}{(0 if cut else start) + w['atMs'] / 1000:.2f} \"{w['text']}\": {w['problem']}. Reframe that shot in the shots file",
              file=sys.stderr)
    if whole:
        def most(g):
            near = [z["scale"] for z in zoom + slow if z["from"] < g["to"] and z["to"] > g["from"]]
            return max(max(p["box"][2] / p["src"][2], p["box"][3] / p["src"][3]) for p in g["panels"]) * max([1, *near])
        print(f"  the source is enlarged {max(most(g) for g in segs):.2f}x at most")
    if topic:
        print("  " + edit.pace(clip, [p["at"] for p in cut.pieces[1:]] if cut else []))
    if cut:
        print(f"  {len(cut.pieces)} parts, {end - start - dur / fps:.1f}s cut. It now says (/ = a joint):")
        said, joints = [], [p["at"] / fps for p in cut.pieces[1:]]
        for w in toks:
            while joints and w["t"] - start > joints[0] - 0.03:
                joints.pop(0)
                said.append("/")
            said.append(w["w"])
        print("  " + " ".join(said))
    for p in pages[:6]:
        print(f"  {p['startMs'] / 1000:6.2f}  " + " ".join(w["text"] for w in p["words"]))


if __name__ == "__main__":
    main()
