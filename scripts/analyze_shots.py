"""Work out, shot by shot, what is on screen in a time range and how to lay it out in the output frame.

Usage:
  python analyze_shots.py <video> <start_sec> <end_sec> <out.json> --settings run/settings.json [--offset 0]
  (start/end are times in the ORIGINAL video; --offset is where this file starts, for section downloads)

What it recognises per shot:
  tiles        webcams separated by dark divider lines (video calls, remote panels, reaction streams)
  meme         a tall phone video with only thumbnail webcams around it
  content_face a small static face in a corner over other content (facecam over gameplay / slides)
  people       two or more people in one camera shot
  single       one person (the crop can follow them as they move)
  content      no faces (gameplay, slides, scenery)

Each shot becomes panels: {"box": output rect, "src": source rect, "mode": cover|contain, "track": [[sec, x, y]...]},
plus "faces": [[x, y, size]...] in output pixels (build_clip.py keeps captions off them).
Edit the JSON by hand if a shot needs a different framing; build_clip.py reads it as-is.

Shot times come from each frame's own timestamp, not from counting frames after a seek, so cuts land on the
right frame even when OpenCV's seek is off by a few frames (common with H.264/B-frames).
"""
import argparse
import math
import sys

import cv2
import numpy as np

from common import FACE_MODEL, load_json, output_size, save_json, topic_boxes, topic_caption, utf8

utf8()
ap = argparse.ArgumentParser()
ap.add_argument("video")
ap.add_argument("start", type=float)
ap.add_argument("end", type=float)
ap.add_argument("out")
ap.add_argument("--settings")
ap.add_argument("--offset", type=float, default=0.0)
ap.add_argument("--keep-out", action="append", default=[], metavar="X,Y,W,H",
                help="part of the source picture the crops must leave out, such as a QR code in a corner (repeatable)")
A = ap.parse_args()
S = load_json(A.settings, {}) if A.settings else {}


def opt(key, default):
    v = S.get(key, default)
    return default if v in (None, "") else v


KEEP_OUT = [tuple(float(v) for v in k.split(",")) for k in A.keep_out]
if any(len(k) != 4 for k in KEEP_OUT):
    sys.exit("--keep-out takes X,Y,W,H in pixels of the source video")
OUT_W, OUT_H = output_size(S)
FULL_W, FULL_H = OUT_W, OUT_H
TOPIC = opt("clip_format", "standard") == "topic"
if TOPIC:  # lay out the speaker's part only; the rest of the frame is the picture and the title band
    if FULL_H <= FULL_W:
        sys.exit("clip_format: topic needs orientation: vertical")
    WHOLE = opt("topic_layout", "band") == "full"
    TOP, OUT_H = topic_boxes(FULL_W, FULL_H, WHOLE)[2][1::2]
PORTRAIT = OUT_H >= OUT_W
FACE_Y = 0.27 if TOPIC else 0.42  # face height in the crop; higher in topic, to leave room for the captions
if TOPIC:  # where the captions start, inside the speaker's part: the chin has to stay above it
    _y, _half = topic_caption(FULL_W, FULL_H, float(opt("font_size", 108)), WHOLE)
    CAPTION_TOP = _y - _half - TOP
ANGLE = opt("angle_mode", "auto")
ARRANGE = opt("multi_layout", "auto")
MAX_PANELS = max(1, int(opt("max_panels", 4)))
FOCUS = opt("single_focus", "auto")
SCREEN = opt("screen_content", "auto")
FOLLOW = opt("crop_follow", "auto")
if TOPIC:
    ANGLE = "single"
    FOCUS = "speaker" if FOCUS == "auto" else FOCUS

cap = cv2.VideoCapture(A.video)
FPS = cap.get(cv2.CAP_PROP_FPS) or 30
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
SC = 2 if W >= 1280 else 1  # analyse at half resolution for speed
w2, h2 = W // SC, H // SC
FILE_DUR = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / FPS
if not FACE_MODEL.exists():
    sys.exit(f"the face detection model is missing ({FACE_MODEL}). Run scripts/setup.py --install")
DET = min(1.0, 960 / max(W, H))  # YuNet works best with faces up to ~300 px, so big pictures are scaled down
detector = cv2.FaceDetectorYN.create(str(FACE_MODEL), "", (round(W * DET), round(H * DET)), 0.7, 0.3, 200)

DARK, FULL = 50, 0.92  # dividers are black; meme backgrounds are dark grey (~45)


def runs(mask, min_len):
    out, start = [], None
    for i, v in enumerate(np.append(mask, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


FLAT = 6  # real dividers / backgrounds are one flat colour; dark game or film scenery has texture and noise


def tiles_of(gray):
    d = gray < DARK
    col_div = (d.mean(axis=0) > FULL) & (gray.std(axis=0) < FLAT)
    tiles = []
    for x0, x1 in runs(~col_div, w2 * 0.08):
        sub = gray[:, x0:x1]
        row_div = ((sub < DARK).mean(axis=1) > FULL) & (sub.std(axis=1) < FLAT)
        for y0, y1 in runs(~row_div, h2 * 0.08):
            tiles.append((x0 * SC, y0 * SC, x1 * SC, y1 * SC))
    return tiles or [(0, 0, W, H)]


def tile_kind(tiles):
    if len(tiles) >= 2:
        for t in tiles:
            w, h = t[2] - t[0], t[3] - t[1]
            if w / h < 0.75 and h > H * 0.8 and all(o[3] - o[1] < H * 0.3 for o in tiles if o is not t):
                return "meme"
        return "tiles"
    return "open"  # one picture filling the frame (maybe letterboxed): decided by faces later


def signature(tiles):
    return tuple(round(v / 40) for t in tiles for v in t)


def detect(frame):
    """Every face in a frame, profiles included, in source pixels:
    [(cx, cy, size, (mouth x, y), (eyes x, y))]. size = the taller side, hairline to chin."""
    small = cv2.resize(frame, (round(W * DET), round(H * DET))) if DET < 1 else frame
    found = detector.detect(small)[1]
    out = []
    for f in found if found is not None else []:
        x, y, w, h, rex, rey, lex, ley, _, _, mrx, mry, mlx, mly = (float(v) / DET for v in f[:14])
        out.append((x + w / 2, y + h / 2, max(w, h), ((mrx + mlx) / 2, (mry + mly) / 2),
                    ((rex + lex) / 2, (rey + ley) / 2)))
    return out


# ---------------------------------------------------------------- pass 1: read frames
def pos():
    return cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0


def first_frame(target):
    """Seek a little early, then step forward to the first frame at or after `target` (file time)."""
    cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, target - 3.0) * 1000)
    last, stuck = -1.0, 0
    while cap.grab():
        t = pos()
        if t >= target - 0.5 / FPS:
            ok, f = cap.retrieve()
            return (f, True) if ok else (None, True)
        stuck = stuck + 1 if t <= last else 0
        last = t
        if stuck > 30:  # this file gives no usable timestamps: plain seek and count frames
            break
    cap.set(cv2.CAP_PROP_POS_MSEC, target * 1000)
    ok, f = cap.read()
    return (f if ok else None), False


TARGET, END_T = A.start - A.offset, A.end - A.offset
if TARGET < -0.05:
    sys.exit(f"start {A.start} is before this file begins (--offset {A.offset}): check START and --offset")
frame, use_ts = first_frame(max(TARGET, 0.0))
tiles_per, diffs, grays, found_faces, times = [], [], {}, {}, []
prev = None
while frame is not None:
    t = pos() if use_ts else max(TARGET, 0.0) + len(times) / FPS
    if times and t <= times[-1]:  # a missing or repeated timestamp
        t = times[-1] + 1 / FPS
    if t >= END_T:
        break
    i = len(times)
    times.append(t)
    g = cv2.cvtColor(cv2.resize(frame, (w2, h2)), cv2.COLOR_BGR2GRAY)
    tiles_per.append([(0, 0, W, H)] if TOPIC else tiles_of(g))  # dark studio sets look like webcam dividers
    small = cv2.resize(frame, (96, 54)).astype(np.float32)
    diffs.append(0.0 if prev is None else float(np.abs(small - prev).mean()))
    prev = small
    if i % 3 == 0:
        grays[i] = g
        found_faces[i] = detect(frame)
    ok, frame = cap.read()
    if not ok:
        frame = None
nframes = len(tiles_per)
if nframes == 0:
    sys.exit(f"no frames between {A.start:.2f}s and {A.end:.2f}s: this file covers {A.offset:.2f}s to "
             f"{A.offset + FILE_DUR:.2f}s of the original. Check START/END and --offset.")


def t_at(i):
    """Original-video time of frame i (i == nframes: just after the last frame)."""
    return A.offset + (times[i] if i < nframes else times[-1] + 1 / FPS)

# ---------------------------------------------------------------- pass 2: shots
# Two kinds of cut:
#  - the picture changes a lot from one frame to the next (diff > 38): a camera cut, counted at once
#  - the panel layout changes (a webcam joins, a screen share starts): counted only when the new layout holds for
#    LAYOUT_HOLD_S. Moving dark content (game scenes, film, test patterns) can make the border detection flicker
#    from frame to frame, which would otherwise chop a steady shot into pieces and make the crops jump.
LAYOUT_HOLD_S = 0.5
sigs = [signature(t) for t in tiles_per]
hold = max(2, int(round(FPS * LAYOUT_HOLD_S)))


def settled(i):
    """The layout most frames show from i on, and whether it really is the layout from i on."""
    win = sigs[i:i + hold]
    top = max(set(win), key=win.count)
    return top, win.count(sigs[i]) >= 0.8 * len(win)


cuts = [0]
cur = settled(0)[0]  # the layout of the shot we're in
for i in range(1, nframes):
    if diffs[i] > 38:
        cuts.append(i)
        cur = settled(i)[0]
    elif sigs[i] != cur and settled(i)[1]:
        cuts.append(i)
        cur = sigs[i]
cuts.append(nframes)
shots, carry = [], None
for a, b in zip(cuts, cuts[1:]):
    if b - a < 6:  # transition frames: fold into the previous shot (or the next one, at the very start)
        if shots:
            shots[-1][1] = b
        else:
            carry = a if carry is None else carry
        continue
    shots.append([carry if carry is not None else a, b])
    carry = None
if not shots:
    shots = [[0, nframes]]


def faces_in(i, region, min_frac=0.06):
    """The faces of sampled frame i whose centre is inside region, leaving out the tiny ones."""
    x0, y0, x1, y1 = region
    m = max(12 * SC, min(x1 - x0, y1 - y0) * min_frac)
    return [f for f in found_faces[i] if f[2] >= m and x0 <= f[0] < x1 and y0 <= f[1] < y1]


FROZEN = 0.5  # grey levels: a printed face only has compression noise (~0.1), the stillest person measured 1.7


def frozen(person):
    """A photo or poster on the wall: the pixels of the face don't change."""
    half, diffs_ = person["size"] / 2, []
    for q in person["pts"]:
        g, gp = grays.get(q[0]), grays.get(q[0] - 3)
        if gp is not None:
            x0, x1, y0, y1 = (max(0, int(v / SC)) for v in (q[1] - half, q[1] + half, q[2] - half, q[2] + half))
            diffs_.append(float(np.abs(g[y0:y1, x0:x1].astype(np.int16) - gp[y0:y1, x0:x1]).mean()))
    return len(diffs_) >= 5 and float(np.median(diffs_)) < FROZEN


def clusters_in(region, idx):
    """Group face detections across frames into people: [{cx, cy, size, seen, pts: [(frame, cx, cy, mouth, eyes, size)]}]."""
    cl = []
    for i in idx:
        taken = set()  # two faces in the same frame are two people, however close
        for cx, cy, s, mouth, eyes in faces_in(i, region):
            best, best_d = None, None
            for k, c in enumerate(cl):
                # compare with where the person was last seen, so someone walking across a stage stays one person
                dx, dy = abs(cx - c["lx"]), abs(cy - c["ly"])
                if k not in taken and dx < max(c["size"], W * 0.05) and dy < c["size"] * 1.5:
                    if best_d is None or dx + dy < best_d:
                        best, best_d = k, dx + dy
            if best is None:
                cl.append({"cx": cx, "cy": cy, "size": s, "seen": 0, "pts": []})
                best = len(cl) - 1
            taken.add(best)
            best = cl[best]
            best["lx"], best["ly"] = cx, cy
            n = best["seen"]
            best["cx"] = (best["cx"] * n + cx) / (n + 1)
            best["cy"] = (best["cy"] * n + cy) / (n + 1)
            best["size"] = (best["size"] * n + s) / (n + 1)
            best["seen"] = n + 1
            best["pts"].append((i, cx, cy, mouth, eyes, s))
    need = max(2, int(len(idx) * 0.25))
    cl = sorted([c for c in cl if c["seen"] >= need], key=lambda c: -c["size"])
    cl = [c for c in cl if not frozen(c)] or cl
    # faces much smaller than the main one are posters, photos or a TV in the background, not another person
    return [c for c in cl if c["size"] >= cl[0]["size"] * 0.55] if cl else []


def mouth_values(person):
    """Per sampled frame: how much the mouth area changed since the last sample, minus the eye area's change
    (head movement). The person talking scores highest. [(frame, value), ...]"""
    s = person["size"]
    vals = []

    def patch(g, at, half_h):
        x0, x1 = int((at[0] - s * 0.3) / SC), int((at[0] + s * 0.3) / SC)
        y0, y1 = int((at[1] - half_h) / SC), int((at[1] + half_h) / SC)
        x0, y0 = max(x0, 0), max(y0, 0)
        return g[y0:y1, x0:x1].astype(np.int16)

    for f, _, _, mouth, eyes, _ in person.get("pts", []):
        g, gp = grays.get(f), grays.get(f - 3)
        if g is None or gp is None:
            continue
        m, mp = patch(g, mouth, s * 0.165), patch(gp, mouth, s * 0.165)
        e, ep = patch(g, eyes, s * 0.125), patch(gp, eyes, s * 0.125)
        if m.size and m.shape == mp.shape and e.size and e.shape == ep.shape:
            vals.append((f, float(np.abs(m - mp).mean()) - 0.5 * float(np.abs(e - ep).mean())))
    return vals


BIN_S, HOLD_S = 0.5, 2.0  # speaker turns: scored per half second; each person stays on screen at least 2 s


def speaker_turns(cands, a, b):
    """single_focus: speaker. Who is talking when, as [(from_frame, to_frame, index into cands)]. Mouth activity
    is averaged per half second and smoothed over 1.5 s; the view switches only when someone else is clearly more
    active and the current person has been on for HOLD_S, so it follows the conversation without flickering."""
    step = max(1, int(round(FPS * BIN_S)))
    nb = max(1, math.ceil((b - a) / step))
    tot, cnt = np.zeros((len(cands), nb)), np.zeros((len(cands), nb))
    for k, p in enumerate(cands):
        for f, v in mouth_values(p):
            j = min(nb - 1, max(0, (f - a) // step))
            tot[k, j] += v
            cnt[k, j] += 1
    score = np.where(cnt > 0, tot / np.maximum(cnt, 1), 0.0)
    sm = np.array([np.convolve(np.pad(r, 1, mode="edge"), np.ones(3) / 3, mode="valid") for r in score])
    hold = max(1, int(round(HOLD_S / BIN_S)))
    cur = int(np.argmax(sm[:, :hold].sum(axis=1)))
    turns, start = [], 0
    for j in range(1, nb):
        best = int(np.argmax(sm[:, j]))
        if best != cur and j - start >= hold and sm[best, j] > sm[cur, j] * 1.3 + 0.3:
            turns.append([start, j, cur])
            start, cur = j, best
    turns.append([start, nb, cur])
    if len(turns) > 1 and (turns[-1][1] - turns[-1][0]) * BIN_S < 1.0:  # a last-second switch looks like a glitch
        turns[-2][1] = turns.pop()[1]
    return [(a + s * step, min(b, a + e * step), k) for s, e, k in turns]


def only(person, f0, f1):
    """The same person, with only their detections between two frames (for a speaker turn's crop)."""
    return dict(person, pts=[q for q in person.get("pts", []) if f0 <= q[0] < f1])


def faces_out(panel, idx, a):
    """Faces visible in a panel, in output pixels: [[x, y, size], ...]. For a crop that follows someone, the crop
    is placed where it is at each sampled frame. In the topic format, the main faces of every sampled frame, each
    with its time: [x, y, size, seconds of the original video]."""
    bx, by, bw, bh = panel["box"]
    sw, sh = panel["src"][2], panel["src"][3]
    sc = min(bw / sw, bh / sh) if panel.get("mode") == "contain" else max(bw / sw, bh / sh)
    ox, oy = (bw - sw * sc) / 2, (bh - sh * sc) / 2
    track = panel.get("track")
    out, seen = [], set()
    for i in idx if TOPIC else sorted({idx[0], idx[len(idx) // 2], idx[-1]}):
        if track:
            t, ks = times[i] - times[a], [k[0] for k in track]
            sx = float(np.interp(t, ks, [k[1] for k in track]))
            sy = float(np.interp(t, ks, [k[2] for k in track]))
        else:
            sx, sy = panel["src"][0], panel["src"][1]
        for cx, cy, size, _, _ in faces_in(i, (sx, sy, sx + sw, sy + sh), 0.04):
            x, y = bx + ox + (cx - sx) * sc, by + oy + (cy - sy) * sc
            k = (round(x / 40), round(y / 40))
            if TOPIC:
                out.append([round(x), round(y), round(size * sc), round(t_at(i), 3)])
            elif bx <= x <= bx + bw and by <= y <= by + bh and k not in seen:
                seen.add(k)
                out.append([round(x), round(y), round(size * sc)])
    if TOPIC and out:  # posters and people far behind don't count
        big = float(np.median(sorted(f[2] for f in out)[-len(idx):]))
        out = [f for f in out if f[2] >= big * 0.55]
    return out


def content_box(tile, idx):
    """Trim letterbox / pillarbox bars inside a tile."""
    x0, y0, x1, y1 = tile
    g = grays[idx[len(idx) // 2]][y0 // SC:y1 // SC, x0 // SC:x1 // SC] >= 28
    rows = np.where(g.mean(axis=1) > 0.05)[0]
    cols = np.where(g.mean(axis=0) > 0.05)[0]
    if not len(rows) or not len(cols):
        return list(tile)
    return [x0 + int(cols[0]) * SC, y0 + int(rows[0]) * SC, x0 + (int(cols[-1]) + 1) * SC, y0 + (int(rows[-1]) + 1) * SC]


# ---------------------------------------------------------------- framing helpers
def fit_rect(region, focus, aspect, face_y=FACE_Y, height=None):
    """A rect of the given aspect inside region, centred on focus (face at face_y of the height)."""
    x0, y0, x1, y1 = region
    rw, rh = x1 - x0, y1 - y0
    h = min(height or rh, rh)
    w = h * aspect
    if w > rw:
        w, h = rw, rw / aspect
    x = min(max(focus[0] - w / 2, x0), x1 - w)
    y = min(max(focus[1] - h * face_y, y0), y1 - h)
    return [round(x), round(y), round(w), round(h)]


def content_panel(region, aspect):
    """Cover-crop if that keeps most of the picture, otherwise show it whole over a blurred copy."""
    x0, y0, x1, y1 = region
    rw, rh = x1 - x0, y1 - y0
    keep = min(1.0, (rh * aspect) / rw) if rw / rh > aspect else min(1.0, (rw / aspect) / rh)
    if keep < 0.6 and not TOPIC:  # in a podcast, no face usually means a head turned away: keep the shot full
        return {"src": [x0, y0, rw, rh], "mode": "contain"}
    return {"src": fit_rect(region, ((x0 + x1) / 2, (y0 + y1) / 2), aspect, 0.5), "mode": "cover"}


HAIR, HAIR_MIN, CHIN = 0.82, 0.76, 0.50  # from the face's centre, in face sizes: top of the hair or cap, and the chin


def topic_panel(region, person, box, a):
    """clip_format: topic. The largest crop that keeps the whole head: hair and cap under the title band, chin above
    the captions. The crop moves with the person when the head moves too much for one position."""
    x0, y0, x1, y1 = region
    rw, rh = x1 - x0, y1 - y0
    aspect, line = box[2] / box[3], CAPTION_TOP / box[3]

    def windows(v):
        return np.lib.stride_tricks.sliding_window_view(np.pad(v, 4, mode="edge"), 9)  # 9 samples around each one

    fr = np.array([p[0] for p in person["pts"]])
    xs, ys, ss = (np.array([p[k] for p in person["pts"]], dtype=float) for k in (1, 2, 5))
    smooth = lambda v: windows(v).mean(axis=1)
    cx, cy, size = smooth(xs), smooth(ys), smooth(ss)
    # the lowest chin and the highest hair around each moment, so the crop is already there when the head nods
    chin = smooth(windows(ys + ss * CHIN).max(axis=1))
    hair, hair_min = (smooth(windows(ys - ss * k).min(axis=1)) for k in (HAIR, HAIR_MIN))

    def tops(h):
        """Where the crop starts at each sample: hair first, then as low as the chin needs."""
        best = np.minimum(hair, cy - h * FACE_Y)
        return np.clip(np.maximum(best, np.minimum(chin - h * line, hair_min)), y0, y1 - h)

    def bad(h, top):
        """Share of the samples with the chin under the captions or the hair under the band."""
        return float(np.mean((ys + ss * CHIN - top > h * line * 1.01) | (ys - ss * HAIR_MIN < top - rh * 0.005)))

    most = min(rh, rw / aspect, max(person["size"] * 5, rh * 0.5))
    # biggest crop first: a smaller one has to be clearly better
    height, score = most, 9.0
    for h in np.arange(most, min(most, rh * 0.6) - 1, -rh * 0.01):
        b = bad(h, tops(h))
        if b < score - 0.01:
            height, score = h, b
    top, width = tops(height), height * aspect

    lo, hi = np.percentile(xs, [10, 90])  # ignore the odd misdetection
    move_x = FOLLOW == "smooth" or hi - lo >= W * 0.06
    still = float(np.clip(np.median(top), y0, y1 - height))
    move_y = FOLLOW == "smooth" or bad(height, still) > score + 0.01
    if FOLLOW == "fixed":
        move_x = move_y = False
    left = np.clip((cx if move_x else np.full(len(cx), person["cx"])) - width / 2, x0, x1 - width)
    if not move_y:
        top = np.full(len(top), still)
    panel = {"src": [round(left[0]), round(top[0]), round(width), round(height)], "mode": "cover"}
    if move_x or move_y:
        keys, last = [], None
        for f, x, y in zip(fr, left, top):
            if last is None or f - last >= FPS * 0.25 or f == fr[-1]:
                keys.append([round(times[int(f)] - times[a], 3), round(float(x), 1), round(float(y), 1)])
                last = f
        panel["track"] = keys
    return panel


def face_panel(region, person, aspect, tight):
    size = person["size"]
    rh = region[3] - region[1]
    height = None
    if tight:  # several people share one shot: head-and-shoulders crop per person
        height = max(size * 3.2, rh * 0.35)
    elif size < rh * 0.12:  # far away (stage, wide shot): zoom in a little
        height = max(size * 6, rh * 0.75)
    return {"src": fit_rect(region, (person["cx"], person["cy"]), aspect, FACE_Y, height), "mode": "cover",
            "_person": person, "_region": region, "_height": height}


def boxes(k, kind):
    """Output rects for k panels."""
    Wo, Ho = OUT_W, OUT_H
    if k <= 1:
        return [[0, 0, Wo, Ho]]
    arr = ARRANGE
    if kind == "content_face" and k == 2:
        if PORTRAIT:
            hc = round(Ho * 0.58)
            return [[0, 0, Wo, hc], [0, hc, Wo, Ho - hc]]
        wc = round(Wo * 0.62)
        return [[0, 0, wc, Ho], [wc, 0, Wo - wc, Ho]]
    if arr == "auto":
        arr = {2: "stack", 3: "main_plus_row", 4: "grid"}.get(k, "main_plus_row")
        if kind == "tiles_main":  # one webcam clearly bigger than the rest: keep it big
            arr = "main_plus_row"
    if arr == "stack":
        if PORTRAIT:
            hs = [round(Ho * i / k) for i in range(k + 1)]
            return [[0, hs[i], Wo, hs[i + 1] - hs[i]] for i in range(k)]
        ws = [round(Wo * i / k) for i in range(k + 1)]
        return [[ws[i], 0, ws[i + 1] - ws[i], Ho] for i in range(k)]
    if arr == "grid":
        rows = math.ceil(k / 2)
        out = []
        for i in range(k):
            r, c = divmod(i, 2)
            last_single = (k % 2 == 1 and i == k - 1)
            y, h = round(Ho * r / rows), round(Ho / rows)
            out.append([0, y, Wo, h] if last_single else [round(Wo * c / 2), y, round(Wo / 2), h])
        return out
    # main_plus_row: first panel takes half, the rest share the other half
    rest = k - 1
    if PORTRAIT:
        out = [[0, 0, Wo, Ho // 2]]
        y, h = Ho // 2, Ho - Ho // 2
        if rest <= 3:
            ws = [round(Wo * i / rest) for i in range(rest + 1)]
            out += [[ws[i], y, ws[i + 1] - ws[i], h] for i in range(rest)]
        else:
            out += [[(i % 2) * Wo // 2, y + (i // 2) * h // 2, Wo // 2, h // 2] for i in range(4)]
        return out
    out = [[0, 0, Wo // 2, Ho]]
    x, w = Wo // 2, Wo - Wo // 2
    if rest <= 3:
        hs = [round(Ho * i / rest) for i in range(rest + 1)]
        out += [[x, hs[i], w, hs[i + 1] - hs[i]] for i in range(rest)]
    else:
        out += [[x + (i % 2) * w // 2, (i // 2) * Ho // 2, w // 2, Ho // 2] for i in range(4)]
    return out


def tracked(panel, box, seg_start_frame, idx):
    """Let the crop follow a moving person: keyframes [[sec, x, y], ...] relative to the shot start."""
    person = panel.pop("_person", None)
    region = panel.pop("_region", None)
    height = panel.pop("_height", None)
    if person is None or FOLLOW == "fixed" or len(person["pts"]) < 4:
        return panel
    xs = np.array([p[1] for p in person["pts"]])
    lo, hi = np.percentile(xs, [10, 90])  # ignore the odd misdetection
    if FOLLOW == "auto" and hi - lo < W * 0.06:
        return panel
    fr = np.array([p[0] for p in person["pts"]], dtype=float)
    ys = np.array([p[2] for p in person["pts"]])
    k = min(9, len(xs))
    kern = np.ones(k) / k
    xs_s = np.convolve(np.pad(xs, (k // 2, k - 1 - k // 2), mode="edge"), kern, mode="valid")
    ys_s = np.convolve(np.pad(ys, (k // 2, k - 1 - k // 2), mode="edge"), kern, mode="valid")
    aspect = box[2] / box[3]
    keys, last = [], None
    for f, x, y in zip(fr, xs_s, ys_s):
        if last is not None and f - last < FPS * 0.5:
            continue
        r = fit_rect(region, (x, y), aspect, FACE_Y, height)
        keys.append([round(times[int(f)] - times[seg_start_frame], 3), r[0], r[1]])
        last = f
    if len(keys) >= 2:
        panel["track"] = keys
        panel["src"][0], panel["src"][1] = keys[0][1], keys[0][2]
    return panel


# ---------------------------------------------------------------- pass 3: decide each shot
segments = []


def leave_out(p, a):
    """--keep-out: slide a crop sideways until it no longer shows those parts of the picture."""
    if p.get("mode") != "cover":
        return
    w, h = p["src"][2:]
    keys = p.get("track") or [[0, p["src"][0], p["src"][1]]]
    middle = sum(k[1] for k in keys) / len(keys) + w / 2
    lo, hi = 0, W
    for kx, ky, kw, kh in KEEP_OUT:
        if min(k[2] for k in keys) < ky + kh and max(k[2] for k in keys) + h > ky:
            if kx + kw / 2 < middle:
                lo = max(lo, kx + kw)
            else:
                hi = min(hi, kx)
    if hi - lo < w:
        print(f"warning: {t_at(a):.2f}: the crop is too wide to leave out every --keep-out area", file=sys.stderr)
        return
    for k in keys:
        k[1] = min(max(k[1], lo), hi - w)
    p["src"][0] = round(keys[0][1])


def emit(a, b, items, kind, idx):
    """Turn a shot's (or speaker turn's) chosen views into panels and add it as a segment."""
    rects = boxes(len(items), kind)
    panels = []
    for (what, payload), box in zip(items, rects):
        aspect = box[2] / box[3]
        if what == "content":
            p = content_panel(payload, aspect)
        elif what == "cam":
            tile, person = payload
            p = {"src": fit_rect(content_box(tile, idx), (person["cx"], person["cy"]), aspect), "mode": "cover"}
        elif what == "facecam":
            region, person = payload
            p = {"src": fit_rect(region, (person["cx"], person["cy"]), aspect, 0.45, person["size"] * 3.0),
                 "mode": "cover"}
        elif what == "tight":
            region, person = payload
            p = face_panel(region, person, aspect, tight=True)
        else:  # person
            region, person = payload
            p = (topic_panel(region, person, box, a) if TOPIC and len(person["pts"]) >= 4 else
                 face_panel(region, person, aspect, tight=False))
        p = tracked(p, box, a, idx)
        for k in ("_person", "_region", "_height"):
            p.pop(k, None)
        leave_out(p, a)
        p["box"] = box
        panels.append(p)
    faces = [f for p in panels for f in faces_out(p, idx, a)]
    segments.append({"start": round(t_at(a), 3), "end": round(t_at(b), 3),
                     "layout": kind, "panels": panels, "faces": faces})


for a, b in shots:
    idx = [i for i in range(a, b) if i in grays] or [max(i for i in grays if i <= a)]
    turns = None  # single_focus: speaker can split one shot into several views, one per speaker turn
    sigs = [signature(tiles_per[i]) for i in range(a, b)]
    common_sig = max(set(sigs), key=sigs.count)
    tiles = tiles_per[a + sigs.index(common_sig)]
    tk = tile_kind(tiles)
    items = []  # (kind, panel-maker(aspect, tight) )
    kind = tk

    if tk in ("tiles", "meme"):
        meme = None
        if tk == "meme":
            meme = next(t for t in tiles if (t[2] - t[0]) / (t[3] - t[1]) < 0.75 and t[3] - t[1] > H * 0.8)
        cams = [t for t in tiles if t is not meme]
        cams.sort(key=lambda t: -(t[2] - t[0]) * (t[3] - t[1]))
        cam_people = []
        for t in cams:
            cl = clusters_in(t, idx)
            person = cl[0] if cl else {"cx": (t[0] + t[2]) / 2, "cy": t[1] + (t[3] - t[1]) * 0.42,
                                       "size": (t[2] - t[0]) * 0.2, "pts": []}
            cam_people.append((t, person))
        show_content = meme is not None and SCREEN in ("auto", "fill", "with_faces")
        if meme is not None and SCREEN == "faces_only":
            show_content = False
        if ANGLE == "single" and FOCUS == "content" and meme is None:
            # "show the whole picture": all tiles together, as one image
            items = [("content", (min(t[0] for t in tiles), min(t[1] for t in tiles),
                                  max(t[2] for t in tiles), max(t[3] for t in tiles)))]
            kind = "content"
        elif ANGLE == "single" or (meme is not None and SCREEN in ("auto", "fill")):
            if show_content or (ANGLE == "single" and FOCUS == "content" and meme is not None):
                items = [("content", meme)]
                kind = "meme"
            else:
                items = [("cam", cam_people[0])]
                kind = "single"
                if FOCUS == "speaker" and len(cam_people) > 1:
                    turns = [(f0, f1, [("cam", (cam_people[k][0], only(cam_people[k][1], f0, f1)))])
                             for f0, f1, k in speaker_turns([tp[1] for tp in cam_people], a, b)]
        else:
            if show_content:
                items.append(("content", meme))
            # reading order (top-left first) keeps people where viewers expect them
            ordered = sorted(cam_people[: MAX_PANELS - len(items)], key=lambda tp: (round(tp[0][1] / H * 4), tp[0][0]))
            dominant = False
            if len(ordered) >= 3 and not show_content:
                biggest = max(ordered, key=lambda tp: (tp[0][2] - tp[0][0]) * (tp[0][3] - tp[0][1]))
                area = lambda tp: (tp[0][2] - tp[0][0]) * (tp[0][3] - tp[0][1])
                if area(biggest) > 1.5 * min(area(tp) for tp in ordered):  # one big webcam + small ones
                    ordered.remove(biggest)
                    ordered.insert(0, biggest)
                    dominant = True
            items += [("cam", tp) for tp in ordered]
            kind = "meme+faces" if show_content else (
                ("tiles_main" if dominant else "tiles") if len(items) > 1 else "single")
    else:
        region = content_box(tiles[0], idx)
        cw, ch = region[2] - region[0], region[3] - region[1]
        people = clusters_in(region, idx)
        facecam = None
        # a facecam is a small face that stays put in a corner. Check every face, not just the biggest: in games
        # and films the characters' faces are often bigger than the streamer's
        for p in [] if TOPIC else people:
            rel_x, rel_y = (p["cx"] - region[0]) / cw, (p["cy"] - region[1]) / ch
            xs = [q[1] for q in p["pts"]]
            # still = moves less than about its own size (a streamer shifting in their chair), unlike game characters
            static = (max(xs) - min(xs)) < max(cw * 0.03, p["size"] * 0.8) if xs else True
            if p["size"] < cw * 0.11 and static and (rel_x < 0.3 or rel_x > 0.7) and (rel_y < 0.4 or rel_y > 0.6):
                facecam = p
                break
        if facecam is not None:
            kind = "content_face"
            if ANGLE == "single":
                items = [("content", region)] if FOCUS in ("content", "auto") else [("person", (region, facecam))]
            elif SCREEN == "faces_only":
                items = [("person", (region, facecam))]
            elif SCREEN == "fill":
                items = [("content", region)]
            else:
                items = [("content", region), ("facecam", (region, facecam))]
        elif not people:
            kind = "content"
            items = [("content", region)]
        elif len(people) == 1 or ANGLE == "single":
            kind = "single"
            target = people[0]
            if FOCUS == "speaker" and len(people) > 1:
                turns = [(f0, f1, [("person", (region, only(people[k], f0, f1)))])
                         for f0, f1, k in speaker_turns(people, a, b)]
            if FOCUS == "center":
                target = {"cx": region[0] + cw / 2, "cy": region[1] + ch * 0.42, "size": people[0]["size"], "pts": []}
            if FOCUS == "content":
                items = [("content", region)]
            else:
                items = [("person", (region, target))]
        else:
            group = people[:MAX_PANELS]
            span = max(p["cx"] + p["size"] for p in group) - min(p["cx"] - p["size"] for p in group)
            one_crop_w = ch * (OUT_W / OUT_H)
            if span < one_crop_w * 0.9:  # everyone fits in one frame anyway
                kind = "single"
                cx = sum(p["cx"] for p in group) / len(group)
                cy = sum(p["cy"] for p in group) / len(group)
                items = [("person", (region, {"cx": cx, "cy": cy, "size": max(p["size"] for p in group), "pts": []}))]
            else:
                kind = "people"
                group.sort(key=lambda p: p["cx"])
                items = [("tight", (region, p)) for p in group]

    for f0, f1, its in turns or [(a, b, items)]:
        emit(f0, f1, its[:MAX_PANELS], kind, [i for i in idx if f0 <= i < f1] or idx)

# merge neighbours that ended up identical (false cuts)
merged = []
for s in segments:
    if merged and merged[-1]["layout"] == s["layout"] and len(merged[-1]["panels"]) == len(s["panels"]) and all(
        "track" not in p and "track" not in q and p.get("mode") == q.get("mode")
        and max(abs(p["src"][k] - q["src"][k]) for k in range(4)) < 40
        for p, q in zip(merged[-1]["panels"], s["panels"])
    ):
        merged[-1]["end"] = s["end"]
        merged[-1]["faces"] = (merged[-1].get("faces", []) + s.get("faces", []))[:None if TOPIC else 12]
        continue
    merged.append(s)

if TOPIC:
    for s in merged:
        s["panels"] = [dict(p, box=[p["box"][0], p["box"][1] + TOP, *p["box"][2:]]) for p in s["panels"]]
        s["faces"] = [[f[0], f[1] + TOP, *f[2:]] for f in s["faces"]]

save_json(A.out, {"source": {"path": A.video, "w": W, "h": H, "fps": FPS}, "out": {"w": FULL_W, "h": FULL_H},
                  "format": "topic" if TOPIC else "standard", **({"topicLayout": "full"} if TOPIC and WHOLE else {}),
                  "start": A.start, "end": A.end, "offset": A.offset, "segments": merged})
for s in merged:
    desc = " ".join(f"{p['mode'][:3]}{'~' if 'track' in p else ''}{p['src']}" for p in s["panels"])
    print(f"{s['start']:9.2f}-{s['end']:9.2f}  {s['layout']:12s} {desc}")
