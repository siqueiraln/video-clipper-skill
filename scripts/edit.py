"""The optional edit of a topic clip (build_clip.py --edit edit.json): which parts of the speech play and in what order.

Every time in the file is a time of the ORIGINAL video, in seconds or mm:ss, as everywhere else in the skill; this
module works out where it lands in the finished clip.

  "parts":  ["52.1-56.2", "50.6-52.1", "56.2-105.9"]   played in this order (default: --start to --end, whole)
  "pauses": {"longer_than": 0.5, "leave": 0.15, "keep": ["99.7-101.2"]}   silences to shorten, and the ones to keep
  "images": [{"file": "a.jpg", "start": 60.1, "end": 62.4, "where": "top" | "full", "focus": "50% 30%",
              "move": "in" | "out" | "left" | "right" | "none", "change": "cut" | "fast", "crop": 1.0}]
            top = above the title band; full = fills the screen behind the band. No "file" = the clip's --image
            "file" can also be a folder of numbered .png frames (an animation of yours, see-through or not, at the clip's
            fps): it plays once from "start", on over the joints, and needs no "end". "where": "over" = such a folder, the
            size of the whole screen, over the speaker and under the captions
  "zooms":  [{"start": 70.2, "end": 71.4, "scale": 1.2}]   quick zoom on the speaker's face, held, then back. It is made
            smaller when the head wouldn't fit between the band and the captions. "grow": true = it grows until the end and
            snaps back; "warm": 0 to 1 = the colours get warmer with it
  "sounds": [{"file": "whoosh.mp3", "at": 70.2, "under_db": 14, "length": 1.5}]   sound effects; under_db = how far their
            loudest moment stays below the voice's (at least 3)
  "cover": 60.4   the moment of the cover picture: no captions, with the title even when the clip has none
  "highlight": ["words of the title", ...]   shown in the band_highlight colour
A relative "file" is looked for next to the edit file.
"""
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

from common import need, parse_time

KEYS = {"parts", "pauses", "images", "zooms", "sounds", "highlight", "cover"}
PAUSE_KEYS = {"longer_than": None, "leave": None, "keep": None}
SOUND_KEYS = {"file": None, "at": None, "under_db": None, "length": None}
ZOOM_KEYS = {"start": None, "end": None, "scale": None, "grow": (True, False), "warm": None}
PUSH_RATE = 0.025  # slow_push: at most this much per second
ZOOM_IN, ZOOM_OUT = 4, 7  # frames at 30 fps
EYES = 0.02  # where glasses end, from the face's centre, in face sizes
HAIR, CHIN = 0.80, 0.50  # from the face's centre, in face sizes (see analyze_shots.py)
IMAGE_KEYS = {"file": None, "start": None, "end": None, "where": ("top", "full", "over"), "focus": None,
              "move": ("in", "out", "left", "right", "none"), "change": ("cut", "fast"), "crop": None}
RATE = 16000


def span(text):
    """'52.1-56.2' or [52.1, 56.2] -> (52.1, 56.2)"""
    ab = text if isinstance(text, list) else re.split(r"\s*-\s*(?=\d)", str(text).strip(), maxsplit=1)
    if len(ab) != 2:
        sys.exit(f"edit file: '{text}' is not a START-END time range")
    a, b = (parse_time(x) for x in ab)
    if b <= a:
        sys.exit(f"edit file: '{text}' ends before it starts")
    return a, b


def levels(path, a, b, offset):
    """Loudness in dB of every 10 ms of the source's sound between a and b."""
    raw = subprocess.run([need("ffmpeg"), "-nostdin", "-v", "error", "-ss", f"{max(a - offset, 0):.3f}", "-i", str(path),
                          "-t", f"{b - a:.3f}", "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                         capture_output=True).stdout
    x = np.frombuffer(raw[:len(raw) // 2 * 2], np.int16).astype(float) / 32768
    n = RATE // 100
    return 20 * np.log10(np.sqrt((x[:len(x) // n * n].reshape(-1, n) ** 2).mean(axis=1)) + 1e-6)


def shorten(parts, pauses, path, offset):
    """Cut the silences longer than `longer_than` down to `leave`. Silence is measured on the sound, 20 dB under the
    voice, not taken from the transcript, whose word times can be off by half a second. Laughter isn't silence."""
    longest, leave = float(pauses.get("longer_than", 0.5)), float(pauses.get("leave", 0.15))
    if longest < leave:
        sys.exit(f"edit file: in pauses, longer_than ({longest:g}) can't be smaller than leave ({leave:g}): a silence would get longer")
    keep = [span(k) for k in pauses.get("keep", [])]
    out = []
    for a, b in parts:
        lv = levels(path, a, b, offset)
        quiet = lv < (np.percentile(lv, 75) - 20 if len(lv) else 0)
        i, at = 0, a
        while i < len(quiet):
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            t0, t1 = a + i / 100, a + j / 100
            if t1 - t0 > longest and not any(k0 < t1 and k1 > t0 for k0, k1 in keep):
                out.append((at, t0 + leave / 2))
                at = t1 - leave / 2
            i = max(j, i + 1)
        out.append((at, b))
    return out


class Timeline:
    """The parts that play, on whole frames: [{a, b: original seconds, first: source frame, at: clip frame, n: frames}]."""

    def __init__(self, parts, offset, fps):
        self.fps, self.offset, self.pieces, at = fps, offset, [], 0
        self.asked = parts  # as written in the edit file; load() keeps them when the pauses come out
        for a, b in parts:
            first = round((a - offset) * fps)
            n = round((b - offset) * fps) - first  # both ends rounded alike: parts that touch stay touching
            if n > 0:
                self.pieces.append({"a": offset + first / fps, "b": offset + (first + n) / fps, "first": first,
                                    "at": at, "n": n})
                at += n
        self.frames = at
        order = sorted(self.pieces, key=lambda p: p["a"])
        for p, q in zip(order, order[1:]):
            if q["a"] < p["b"] - 0.5 / fps:
                sys.exit(f"edit file: the parts {p['a']:.2f}-{p['b']:.2f} and {q['a']:.2f}-{q['b']:.2f} overlap: "
                         "the same words would play twice")

    def piece_at(self, t):
        """The piece that plays the moment t, or None. A piece's start is on a whole frame, so it can fall a little after
        the time asked for: within a frame of it, the piece that starts there wins over the one that ends there."""
        near = [p for p in self.pieces if abs(p["a"] - t) <= 1 / self.fps]
        if near:
            return min(near, key=lambda p: abs(p["a"] - t))
        return next((p for p in self.pieces if p["a"] <= t <= p["b"] + 1 / self.fps), None)

    def frame_in(self, p, t):
        """The first clip frame that shows what the source shows from t on, inside piece p."""
        return p["at"] + min(max(math.ceil((t - self.offset) * self.fps - p["first"] - 0.05), 0), p["n"])

    def edge(self, p, t):
        """frame_in for a picture: one frame off a joint is rounding, and would flash a single frame of something else,
        so it goes on the joint."""
        f = self.frame_in(p, t) - p["at"]
        return p["at"] + (0 if f <= 1 < p["n"] - 1 else p["n"] if f >= p["n"] - 1 else f)

    def spans(self, a, b):
        """[from, to) clip frames for a stretch of the original; several when the edit split it."""
        out = []
        for p in self.pieces:
            f0, f1 = self.edge(p, a), self.edge(p, b)
            if f1 > f0:
                if out and out[-1][1] == f0:
                    out[-1][1] = f1
                else:
                    out.append([f0, f1])
        return out

    def sec(self, p, t):
        return (p["at"] + min(max((t - p["a"]) * self.fps, 0), p["n"])) / self.fps

    def words(self, toks, start):
        """Caption words moved to where they are heard, in `start` + clip time. A word whose middle is in a part the edit
        file asks for always stays: with the piece that has most of it or, when it falls in a shortened pause, with the
        next piece of that part. Any other word stays only if a good share of it is heard."""
        out = []
        for k, w in enumerate(toks):
            e = max(w.get("e", w["t"] + 0.2), w["t"] + 0.01)  # a word can come with no length at all
            over = [(min(e, p["b"]) - max(w["t"], p["a"]), -i) for i, p in enumerate(self.pieces)]
            best, i = max(over)
            p = self.pieces[-i]
            heard = sum(max(x[0], 0) for x in over)  # a pause cut inside a word splits it in two
            if heard <= 0.3 * (e - w["t"]):  # only a sliver of it, or nothing
                mid = (w["t"] + e) / 2
                x, y = next((s for s in self.asked if s[0] <= mid <= s[1]), (1, 0))
                own = [q for q in self.pieces if x <= (q["a"] + q["b"]) / 2 <= y]
                if not own:
                    continue  # its part was left out
                p = min((q for q in own if q["a"] >= mid), key=lambda q: q["a"], default=max(own, key=lambda q: q["a"]))
            t = self.sec(p, w["t"])
            out.append((t, k, dict(w, t=start + t, e=start + max(self.sec(p, e), t + 0.05), piece=p["at"])))
        out.sort(key=lambda x: x[:2])
        moved = {q["at"] for p, q in zip(self.pieces, self.pieces[1:]) if not 0 <= q["a"] - p["b"] < 2}
        res, last = [], 0
        for _, _, w in out:
            piece = w.pop("piece")
            if piece != last and piece in moved:
                w["brk"] = True  # what follows wasn't said right after: never on one caption
            last = piece
            res.append(w)
        return res


def check(item, keys, what):
    """Stop on a misspelled key or value: it would otherwise be ignored in silence."""
    for k, v in item.items():
        if k not in keys:
            sys.exit(f"edit file: unknown key '{k}' in {what} {item}")
        if keys[k] and v not in keys[k]:
            sys.exit(f"edit file: {k} must be one of {', '.join(keys[k])} in {what} {item}")


def images(data, cut, asset, base, base_focus):
    """The pictures of the edit on the clip's frames."""
    out = []
    for x in data.get("images") or []:
        check(x, IMAGE_KEYS, "images")
        if x.get("file") and Path(x["file"]).is_dir():
            out.append(animation(x, cut, asset))
            continue
        if x.get("where") == "over":
            sys.exit(f"edit file: \"where\": \"over\" needs a folder of .png frames in {x}")
        a, b = span([x.get("start", 0), x.get("end", 0)])
        found = cut.spans(a, b)
        if not found:
            print(f"warning: the picture at {a:.2f}-{b:.2f} falls in a part that doesn't play", file=sys.stderr)
        src = asset(x["file"], "images") if x.get("file") else base
        if not src:
            sys.exit(f"edit file: the picture at {a:.2f}-{b:.2f} has no \"file\"")
        for f0, f1 in found:
            out.append({"from": f0, "to": f1, "src": src, "full": x.get("where", "top") == "full",
                        "focus": x.get("focus") or ("50% 50%" if x.get("file") else base_focus),
                        "move": x.get("move", "in"), "change": x.get("change", "cut"),
                        **({"crop": max(float(x["crop"]), 1)} if x.get("crop") else {})})
    out.sort(key=lambda p: (p.get("over", False), p["full"], p["from"]))  # the later one goes on top
    look = lambda p: (p["src"], p["full"], p["focus"], p["move"], p.get("crop"))
    one = []
    for p in out:  # the same picture on both sides of a joint is one picture, moving on without a jump
        if one and not p.get("frames") and look(one[-1]) == look(p) and one[-1]["to"] == p["from"] and p["change"] == "cut":
            one[-1]["to"] = p["to"]
        else:
            one.append(p)
    out = one
    for p, q in zip(out, out[1:]):
        if q["change"] == "fast" and p["full"] == q["full"] and p["to"] == q["from"]:
            p["to"] = min(p["to"] + 4, q["to"])  # stays behind while the next one lands, so the main picture doesn't flash
    return out


def animation(x, cut, asset):
    """A folder of frames as a picture. Its length is its own, counted in the finished clip."""
    if x.get("end") is not None or x.get("crop") or x.get("focus") or x.get("move"):
        sys.exit(f"edit file: a folder of frames plays whole, without end, crop, focus or move: {x}")
    t = parse_time(x.get("start", 0))
    p = cut.piece_at(t)
    if p is None:
        sys.exit(f"edit file: the animation at {t:.2f} falls in a part that doesn't play")
    src, n = asset(x["file"], "images")
    at, over = min(cut.edge(p, t), cut.frames - 1), x.get("where") == "over"
    return {"from": at, "to": min(at + n, cut.frames), "src": src, "frames": n, "full": over or x.get("where") == "full",
            "focus": "50% 50%", "move": "none", "change": "cut", **({"over": True} if over else {})}


def sounds(data, cut, asset):
    """The sound effects, placed in the clip: [{src, atMs, underDb, lengthMs}]."""
    out = []
    for x in data.get("sounds") or []:
        check(x, SOUND_KEYS, "sounds")
        t = parse_time(x.get("at", 0))
        p = cut.piece_at(t)
        if p is None:
            sys.exit(f"edit file: the sound at {t:.2f} falls in a part that doesn't play")
        out.append({"src": asset(x.get("file") or "missing file", "sounds"), "atMs": round(cut.sec(p, t) * 1000),
                    "underDb": max(float(x.get("under_db", 14)), 3), "lengthMs": round(float(x.get("length", 0)) * 1000)})
    return out


def highlighted(data, title):
    """For each word of the title, whether it is highlighted."""
    plain = lambda t: [re.sub(r"[^\w%$]+", "", w.lower()) for w in t.split()]
    words = plain(title)
    marks = [False] * len(words)
    for phrase in data.get("highlight") or []:
        p = plain(phrase)
        at = [i for i in range(len(words) - len(p) + 1) if p and words[i:i + len(p)] == p]
        if not at:
            sys.exit(f"edit file: \"{phrase}\" is not in the title")
        for i in at:
            marks[i:i + len(p)] = [True] * len(p)
    return marks


def zooms(data, cut, segs, box, caption_top, start):
    """The zooms on the clip's frames, one entry per shot they cross: {from, to, scale, x, y: [[frame, y], ...], in:
    frames to get there, out: frames to go back}. (x, y) is the point that stays still; y follows the head."""
    out, fps = [], cut.fps
    fast, back = (max(1, round(k * fps / 30)) for k in (ZOOM_IN, ZOOM_OUT))
    top, height = box[1], box[3]
    line = caption_top - top
    for z in data.get("zooms") or []:
        check(z, ZOOM_KEYS, "zooms")
        a, b = span([z.get("start", 0), z.get("end", 0)])
        want = float(z.get("scale", 1.2))
        found = cut.spans(a, b)
        if not found:
            print(f"warning: the zoom at {a:.2f}-{b:.2f} falls in a part that doesn't play", file=sys.stderr)
        for f0, f1 in found:
            for g in segs:
                x0, x1 = max(f0, g["from"]), min(f1, g["to"])
                faces = [f for f in g["faces"] if len(f) > 3 and x0 <= (f[3] - start) * fps < x1]
                if x1 <= x0 or not faces:
                    continue
                q = np.array(sorted(faces, key=lambda f: f[3]), dtype=float)
                near = lambda v: np.convolve(np.pad(v, 4, mode="edge"), np.ones(9) / 9, mode="valid")
                hair = np.maximum(near(q[:, 1] - q[:, 2] * HAIR) - top, 0)
                chin = near(q[:, 1] + q[:, 2] * CHIN) - top
                scale = min(want, float(np.percentile(line / np.maximum(chin - hair, 1), 10)))
                if scale < 1.04:
                    print(f"warning: no room to zoom at {a:.2f}: the head already fills the space between the band and "
                          "the captions", file=sys.stderr)
                    continue
                if scale < want - 0.01:
                    print(f"note: zoom at {a:.2f} made {scale:.2f}x instead of {want:.2f}x, so the head fits")
                # the point that stays still, chosen so the hair stays in and the chin above the captions
                lo, hi = (scale * chin - line) / (scale - 1), scale * hair / (scale - 1)
                ys = near(np.clip(np.minimum(np.maximum((hair + chin) / 2, lo), hi), 0, height)) + top
                keys = []
                for t, y in zip((q[:, 3] - start) * fps, ys):
                    if not keys or t - keys[-1][0] >= fps * 0.15:
                        keys.append([round(float(t), 1), round(float(y), 1)])
                if z.get("grow"):
                    moves = {"in": x1 - x0, "out": 0, "grow": True}
                else:
                    moves = {"in": fast if x0 == f0 else 0, "out": back if x1 == f1 else 0}
                if z.get("warm"):
                    moves["warm"] = min(max(float(z["warm"]), 0), 1)
                out.append({"from": x0, "to": x1, "scale": round(scale, 3), "x": round(float(np.median(q[:, 0]))),
                            "y": keys, **moves})
    return out


def pushes(percent, segs, zs, pictures, fps, start, height):
    """slow_push: [{from, to, scale, x, y}], one per stretch between cuts, pictures and zooms. It goes on under a zoom's
    way in, so the zoom starts from where it got to."""
    out, end = [], segs[-1]["to"]
    held = [(z["from"] + (0 if z.get("grow") else z["in"]), z["to"] - z["out"]) for z in zs]
    cuts = {0, end} | {g["from"] for g in segs} | {p["from"] for p in pictures if not p.get("over")} | {f for h in held for f in h}
    edges = sorted(f for f in cuts if 0 <= f <= end)
    for a, b in zip(edges, edges[1:]):
        faces = [f for g in segs for f in g["faces"] if len(f) > 3 and a <= (f[3] - start) * fps < b]
        amount = min(percent / 100, (b - a) / fps * PUSH_RATE)
        if any(h0 <= a < h1 for h0, h1 in held) or not faces or amount < 0.004:
            continue
        x, y = (float(np.median([f[k] for f in faces])) for k in (0, 1))
        out.append({"from": a, "to": b, "scale": round(1 + amount, 4), "x": round(x), "y": round(min(max(y, 0), height))})
    return out


def eyes_covered(pictures, segs, top, fps, start):
    """topic_layout: full. A warning for every picture whose upper edge is over the speaker's eyes."""
    for p in pictures:
        low = [f[1] + f[2] * EYES for g in segs for f in g["faces"]
               if len(f) > 3 and p["from"] <= (f[3] - start) * fps < p["to"]]
        if low and not p["full"] and np.percentile(low, 80) > top:
            print(f"warning: clip {p['from'] / fps:.2f}: the picture covers the eyes ({np.percentile(low, 80) - top:.0f} px)",
                  file=sys.stderr)


def zoom_at(zs, frame):
    """(how far in, scale, x, y) at a clip frame; the same curve as in Clip.tsx."""
    for z in zs:
        if z["from"] <= frame < z["to"]:
            p = min((frame - z["from"] + 1) / z["in"] if z["in"] else 1, (z["to"] - frame) / z["out"] if z["out"] else 1, 1)
            return p if z.get("grow") else 1 - (1 - p) ** 3, z["scale"], z["x"], float(np.interp(frame, *zip(*z["y"])))
    return 0.0, 1.0, 0, 0


def zoomed(segs, zs, fps, start, slow=()):
    """Move the faces to where the zooms put them, so the caption check sees the finished picture."""
    for g in segs:
        moved = []
        for x, y, size, *t in g["faces"]:
            frame = (t[0] - start) * fps if t else -1
            e, k, cx, cy = zoom_at(zs, frame)
            p = next((p for p in slow if p["from"] <= frame < p["to"]), None)
            j = 1 + (p["scale"] - 1) * (frame - p["from"]) / (p["to"] - p["from"]) if p else 1
            at = lambda v, c, q: (q + (v - q) * j) * (1 - e) + (c + (v - c) * k) * e  # from the push to the zoom
            moved.append([at(x, cx, p["x"] if p else 0), at(y, cy, p["y"] if p else 0), size * (j * (1 - e) + k * e), *t])
        g["faces"] = moved


def pace(clip, joints):
    """How often the picture changes: camera cuts, joints, pictures coming and going, zooms in and out."""
    fps, t = clip["fps"], clip.get("topic") or {}
    at = {g["from"] for g in clip["segments"][1:]} | set(joints)
    for p in (t.get("images") or []) + [{"from": a, "to": b, "full": True} for a, b in t.get("imageFull") or []]:
        at |= {p["from"], p["to"]}
    for z in t.get("zooms") or []:
        at |= ({z["from"]} if z["in"] else set()) | ({z["to"]} if z["out"] else set())
    found = []
    for f in sorted(x for x in at if 0 < x < clip["durationInFrames"]):
        if not found or f - found[-1] >= 0.3 * fps:  # two things at once are one change
            found.append(f)
    edges = [0, *found, clip["durationInFrames"]]
    still = max(((b - a) / fps, a / fps) for a, b in zip(edges, edges[1:]))
    rate = len(found) / (clip["durationInFrames"] / fps / 60)
    return f"{len(found)} picture changes, {rate:.0f} a minute; longest without one: {still[0]:.1f}s, from {still[1]:.1f}s"


def read(path):
    try:
        return json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    except OSError:
        sys.exit(f"--edit: {path} not found, or it can't be read")
    except ValueError as e:
        sys.exit(f"--edit: {path} is not valid JSON: {e}")


def load(path, data, start, end, video, offset, fps):
    """(edit, timeline) from the parsed edit file."""
    if not isinstance(data, dict):
        sys.exit(f"{path}: the edit file must be one {{...}} with any of: {', '.join(sorted(KEYS))}")
    for k in data:
        if k not in KEYS:
            sys.exit(f"{path}: unknown key '{k}' (known: {', '.join(sorted(KEYS))})")
    for name in ("images", "zooms", "sounds"):
        items = data.get(name) or []
        if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
            sys.exit(f"edit file: {name} must be a list of {{...}}, not {items}")
    if data.get("pauses"):
        if not isinstance(data["pauses"], dict):
            sys.exit(f"edit file: pauses must be {{...}}, not {data['pauses']}")
        check(data["pauses"], PAUSE_KEYS, "pauses")
    for x in (data.get("images") or []) + (data.get("sounds") or []):
        if x.get("file"):
            x["file"] = str(Path(path).expanduser().resolve().parent / Path(x["file"]).expanduser())
    parts = [span(p) for p in data.get("parts") or [[start, end]]]
    for a, b in parts:
        if a < start - 0.01 or b > end + 0.01:
            sys.exit(f"edit file: the part {a:.2f}-{b:.2f} is outside --start/--end: shots and captions only cover that range")
    asked = parts
    if data.get("pauses"):
        parts = shorten(parts, data["pauses"], video, offset)
    line = Timeline(parts, offset, fps)
    line.asked = asked  # before the pauses came out: only these ends leave words out
    return data, line
