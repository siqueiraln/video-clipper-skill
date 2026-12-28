"""The optional edit of a topic clip (build_clip.py --edit edit.json): which parts of the speech play and in what order.

Every time in the file is a time of the ORIGINAL video, in seconds or mm:ss, as everywhere else in the skill; this
module works out where it lands in the finished clip.

  "parts":  ["52.1-56.2", "50.6-52.1", "56.2-105.9"]   played in this order (default: --start to --end, whole)
  "pauses": {"longer_than": 0.5, "leave": 0.15, "keep": ["99.7-101.2"]}   silences to shorten, and the ones to keep
"""
import math
import re
import subprocess
import sys

import numpy as np

from common import need, parse_time

KEYS = {"parts", "pauses"}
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
        for a, b in parts:
            first, n = round((a - offset) * fps), round((b - a) * fps)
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

    def frame_in(self, p, t):
        """The first clip frame that shows what the source shows from t on, inside piece p."""
        return p["at"] + min(max(math.ceil((t - self.offset) * self.fps - p["first"] - 0.05), 0), p["n"])

    def spans(self, a, b):
        """[from, to) clip frames for a stretch of the original; several when the edit split it."""
        out = []
        for p in self.pieces:
            f0, f1 = self.frame_in(p, a), self.frame_in(p, b)
            if f1 > f0:
                if out and out[-1][1] == f0:
                    out[-1][1] = f1
                else:
                    out.append([f0, f1])
        return out

    def sec(self, p, t):
        return (p["at"] + min(max((t - p["a"]) * self.fps, 0), p["n"])) / self.fps

    def words(self, toks, start):
        """Caption words moved to where they are heard, in `start` + clip time. A word goes with the part that has most
        of it; one that falls in a shortened pause starts with the next part."""
        out = []
        for k, w in enumerate(toks):
            e = w.get("e", w["t"] + 0.2)
            over = [(min(e, p["b"]) - max(w["t"], p["a"]), -i) for i, p in enumerate(self.pieces)]
            best, i = max(over)
            p = self.pieces[-i]
            if best <= 0:
                later = [q for q in self.pieces if 0 <= q["a"] - w["t"] < 2]
                before = any(0 <= w["t"] - q["b"] < 2 for q in self.pieces)
                if not (later and before):
                    continue  # its part was left out
                p = min(later, key=lambda q: q["a"])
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


def load(path, data, start, end, video, offset, fps):
    """(edit, timeline) from the parsed edit file."""
    for k in data:
        if k not in KEYS:
            sys.exit(f"{path}: unknown key '{k}' (known: {', '.join(sorted(KEYS))})")
    parts = [span(p) for p in data.get("parts") or [[start, end]]]
    for a, b in parts:
        if a < start - 0.01 or b > end + 0.01:
            sys.exit(f"edit file: the part {a:.2f}-{b:.2f} is outside --start/--end: shots and captions only cover that range")
    if data.get("pauses"):
        parts = shorten(parts, data["pauses"], video, offset)
    return data, Timeline(parts, offset, fps)
