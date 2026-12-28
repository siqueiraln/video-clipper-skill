// One short clip cut from a long video, laid out for any output shape.
// Everything comes from the data file written by scripts/build_clip.py:
//   segments -> per shot, which source rectangles go into which panel (optionally moving over time)
//   pages    -> caption groups with word timings
//   style    -> caption style, colours, title, branding, audio
import React, { useEffect, useMemo, useState } from "react";
import { Audio, Video } from "@remotion/media";
import {
  AbsoluteFill,
  Img,
  Sequence,
  continueRender,
  delayRender,
  interpolate,
  spring,
  staticFile,
  useCurrentFrame,
  useVideoConfig,
} from "remotion";

type Rect = [number, number, number, number]; // x, y, w, h
type Key = [number, number, number]; // frame (from segment start), src x, src y
type Panel = { box: Rect; src: Rect; mode?: "cover" | "contain"; track?: Key[] };
// trim: source frame the segment starts on, when the clip plays parts of the source in another order
type Segment = { from: number; to: number; layout: string; panels: Panel[]; trim?: number };
type Word = { text: string; startMs: number; endMs: number; emph?: boolean };
// y: caption height chosen by build_clip.py (caption_position: auto), held for the whole caption so it doesn't
// jump at a camera cut and stays off faces
type Page = { startMs: number; endMs: number; words: Word[]; marker?: boolean; y?: number };

export type ClipStyle = {
  captionStyle: "karaoke" | "pop" | "line" | "boxed" | "none";
  textColor: string;
  activeColor: string;
  outlineColor: string;
  glow: boolean;
  monoGrow: boolean;
  caseMode: "as_spoken" | "upper" | "lower";
  captionPosition: "auto" | "top" | "middle" | "bottom";
  font: string;
  fontSize: number;
  titleShow: boolean;
  titlePosition: "top" | "split" | "bottom";
  titleDuration: "full" | "intro";
  titleBg: string;
  titleText: string;
  watermark: string | null;
  watermarkPosition: "top_left" | "top_right" | "bottom_left" | "bottom_right";
  captionBounce?: number;
  watermarkText?: { text: string; position: "below_captions" | "middle" | "bottom"; opacity: number; size: number };
  progressBar: boolean;
  endCard: string | null;
  zoomOnStatic: boolean;
  seamPx: number;
  seamColor: string;
  backgroundFill: "blur" | "black";
  fadeMs: number;
  music: string | null;
  musicVolume: number;
};

// clip_format: topic. The segments' panels already sit in the speaker's part of the frame.
type Picture = {
  from: number;
  to: number;
  src: string;
  full: boolean; // fills the screen behind the band, instead of the space above it
  focus: string;
  move: "in" | "out" | "left" | "right" | "none";
  change: "cut" | "fast";
  crop?: number; // shows less of the picture, around the focus
  frames?: number; // src is a folder with this many numbered .png frames
  over?: boolean; // see-through, over the speaker
};

// x, y: the point of the frame that stays still; y follows the head ([clip frame, y]). in/out: frames to get there and back (0 = already there)
type Zoom = { from: number; to: number; scale: number; x: number; y: [number, number][]; in: number; out: number; grow?: boolean; warm?: number };
// slow_push: closer to (x, y) little by little, from 1 to scale
type Push = { from: number; to: number; scale: number; x: number; y: number };

export type Topic = {
  layout?: "full"; // the speaker fills the screen, the pictures come up in imageBox, the title is gone after 3 seconds
  image: string | null;
  imageFocus: string;
  imageFull?: [number, number][]; // frames where the picture fills the screen behind the band
  zooms?: Zoom[];
  push?: Push[];
  images?: Picture[]; // more pictures along the clip, over the main one
  imageBox: Rect;
  imageGrow?: number; // the whole picture, frame included, grows this much while it is up
  noTitle?: boolean;
  cover?: boolean; // a still for the cover: the title stays up on any frame
  bandBox: Rect;
  speakerBox?: Rect; // its lower edge fades to black
  bottom?: "blur"; // under the speaker: the shot goes on, blurred and dark, instead of black
  bandBg: string;
  bandText: string;
  bandHighlight?: string;
  titleMarks?: boolean[]; // which words of the title are highlighted
  safe: { top: number; left: number; right: number; bottom: number }; // covered by the app, px at 1080 wide
};

export type ClipData = {
  id: string;
  title: string;
  fps: number;
  width: number;
  height: number;
  src: string;
  sourceW: number;
  sourceH: number;
  startFrame: number;
  durationInFrames: number;
  segments: Segment[];
  pages: Page[];
  style: ClipStyle;
  topic?: Topic;
  parts?: [number, number][]; // [source frame, frames]: render.py joins the sound of these itself
};
export type ClipProps = { data: ClipData };

export const DEMO: ClipData = {
  id: "demo",
  title: "Pass a clip with --props",
  fps: 30,
  width: 1080,
  height: 1920,
  src: "",
  sourceW: 1920,
  sourceH: 1080,
  startFrame: 0,
  durationInFrames: 60,
  segments: [],
  pages: [],
  style: {
    captionStyle: "karaoke",
    textColor: "#ffffff",
    activeColor: "#ff2d2d",
    outlineColor: "#000000",
    glow: true,
    monoGrow: false,
    caseMode: "as_spoken",
    captionPosition: "auto",
    font: "Montserrat",
    fontSize: 108,
    titleShow: true,
    titlePosition: "top",
    titleDuration: "full",
    titleBg: "#ffffff",
    titleText: "#111111",
    watermark: null,
    watermarkPosition: "top_right",
    progressBar: false,
    endCard: null,
    zoomOnStatic: true,
    seamPx: 8,
    seamColor: "#000000",
    backgroundFill: "blur",
    fadeMs: 250,
    music: null,
    musicVolume: 0.08,
  },
};

const CLAMP = { extrapolateLeft: "clamp", extrapolateRight: "clamp" } as const;
const SYSTEM_FONTS = ["segoe ui black", "segoe ui", "arial black", "arial", "impact", "verdana", "tahoma", "georgia"];

// Load a Google Font when the chosen font isn't a common system font; fall back silently if it can't be fetched.
// Returns true once the font can be measured.
const useFont = (font: string): boolean => {
  const [handle] = useState(() =>
    SYSTEM_FONTS.includes(font.toLowerCase()) ? null : delayRender(`font ${font}`, { timeoutInMilliseconds: 20000 }),
  );
  const [ready, setReady] = useState(handle === null);
  useEffect(() => {
    if (ready && handle !== null) continueRender(handle);
  }, [ready, handle]);
  useEffect(() => {
    if (handle === null) return;
    const finish = () => setReady(true);
    const family = encodeURIComponent(font).replace(/%20/g, "+");
    const tries = [`${family}:wght@900`, `${family}:wght@700`, family];
    const attempt = (i: number) => {
      if (i >= tries.length) return finish();
      const link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = `https://fonts.googleapis.com/css2?family=${tries[i]}&display=block`;
      link.onload = () => document.fonts.load(`900 40px "${font}"`).then(finish, finish);
      link.onerror = () => attempt(i + 1);
      document.head.appendChild(link);
    };
    attempt(0);
    const t = setTimeout(finish, 10000);
    return () => clearTimeout(t);
  }, [font, handle]);
  return ready;
};

const srcAt = (panel: Panel, frame: number): [number, number] => {
  const t = panel.track;
  if (!t || t.length === 0) return [panel.src[0], panel.src[1]];
  if (t.length === 1) return [t[0][1], t[0][2]];
  const fs = t.map((k) => k[0]);
  return [interpolate(frame, fs, t.map((k) => k[1]), CLAMP), interpolate(frame, fs, t.map((k) => k[2]), CLAMP)];
};

// 0 = not yet zoomed in, 1 = all the way
const zoomPart = (z: Zoom, frame: number) => {
  const p = Math.min(z.in ? (frame - z.from + 1) / z.in : 1, z.out ? (z.to - frame) / z.out : 1, 1);
  return z.grow ? p : 1 - (1 - p) ** 3;
};
const zoomAt = (z: Zoom, frame: number) => 1 + (z.scale - 1) * zoomPart(z, frame);

const PanelView: React.FC<{ panel: Panel; data: ClipData; trim: number; push: boolean; length: number; at: number }> = ({
  panel,
  data,
  trim,
  push,
  length,
  at,
}) => {
  const frame = useCurrentFrame();
  const [bx, by, bw, bh] = panel.box;
  const [, , sw, sh] = panel.src;
  const [sx, sy] = srcAt(panel, frame);
  const zoom = push ? interpolate(frame, [0, Math.max(length, 1)], [1, 1.05]) : 1;
  const punch = data.topic?.zooms?.find((z) => frame + at >= z.from && frame + at < z.to);
  const video = (scale: number, offX: number, offY: number, extra?: React.CSSProperties) => (
    <Video
      src={staticFile(data.src)}
      trimBefore={trim}
      muted
      objectFit="fill"
      style={{
        position: "absolute",
        left: offX - sx * scale,
        top: offY - sy * scale,
        width: data.sourceW * scale,
        height: data.sourceH * scale,
        ...extra,
      }}
    />
  );
  let inner: React.ReactNode;
  let below: React.ReactNode = null;
  if (panel.mode === "contain") {
    const fit = Math.min(bw / sw, bh / sh);
    const cover = Math.max(bw / sw, bh / sh) * 1.15;
    inner = (
      <>
        {data.style.backgroundFill === "blur" &&
          video(cover, (bw - sw * cover) / 2, (bh - sh * cover) / 2, { filter: "blur(36px) brightness(0.55)" })}
        {video(fit, (bw - sw * fit) / 2, (bh - sh * fit) / 2)}
      </>
    );
  } else {
    const scale = Math.max(bw / sw, bh / sh);
    // the zoom enlarges the video itself, not the finished panel, so it keeps the source's sharpness
    let k = punch ? zoomAt(punch, frame + at) : 1;
    const py = !punch
      ? 0
      : (punch.y.length > 1
          ? interpolate(frame + at, punch.y.map((q) => q[0]), punch.y.map((q) => q[1]), CLAMP)
          : punch.y[0][1]) - by;
    const px = punch ? punch.x - bx : 0;
    let [offX, offY] = [px + ((bw - sw * scale) / 2 - px) * k, py + ((bh - sh * scale) / 2 - py) * k];
    const slow = data.topic?.push?.find((q) => frame + at >= q.from && frame + at < q.to);
    if (slow) {
      // a zoom starts from where the slow push got to
      const e = punch ? zoomPart(punch, frame + at) : 0;
      const j = 1 + ((slow.scale - 1) * (frame + at - slow.from)) / (slow.to - slow.from);
      const full = punch ? punch.scale : 1;
      const mix = (centre: number, still: number, own: number) =>
        (own + (centre - own) * j) * (1 - e) + (still + (centre - still) * full) * e;
      offX = mix((bw - sw * scale) / 2, px, slow.x - bx);
      offY = mix((bh - sh * scale) / 2, py, slow.y - by);
      k = j * (1 - e) + full * e;
    }
    const warm = punch?.warm ? punch.warm * Math.min(1, zoomPart(punch, frame + at) * 2) : 0;
    inner = video(
      scale * k,
      offX,
      offY,
      warm ? { filter: `sepia(${0.35 * warm}) saturate(${1 + 0.5 * warm}) hue-rotate(${-8 * warm}deg)` } : undefined,
    );
    if (data.topic?.bottom === "blur" && by + bh < data.height) {
      // under the panel, its own mirror image: the picture goes on without an edge
      const rows = (bh - offY) / (scale * k) + sy; // source row on the panel's lower edge
      const soft = 0.045 * data.width;
      const mask = `linear-gradient(to bottom, transparent, #000 ${soft}px)`;
      below = (
        <div
          style={{
            position: "absolute",
            left: bx,
            top: by + bh - soft,
            width: bw,
            height: data.height - by - bh + soft,
            overflow: "hidden",
            maskImage: mask,
            WebkitMaskImage: mask,
          }}
        >
          {video(scale * k, offX, 0, {
            top: -(data.sourceH - rows) * scale * k,
            transform: "scaleY(-1)",
            filter: `blur(${0.016 * data.width}px)`,
          })}
          <div
            style={{ position: "absolute", inset: 0, background: "linear-gradient(to bottom, rgba(0,0,0,0.1), rgba(0,0,0,0.75))" }}
          />
        </div>
      );
    }
  }
  return (
    <>
      <div style={{ position: "absolute", left: bx, top: by, width: bw, height: bh, overflow: "hidden", background: "#000" }}>
        <div style={{ position: "absolute", inset: 0, transform: `scale(${zoom})`, transformOrigin: "50% 38%" }}>{inner}</div>
      </div>
      {below}
    </>
  );
};

// Lines on every inner panel edge.
const Seams: React.FC<{ panels: Panel[]; px: number; color: string }> = ({ panels, px, color }) => {
  const { width, height } = useVideoConfig();
  if (px <= 0) return null;
  const lines: React.CSSProperties[] = [];
  for (const { box } of panels) {
    const [x, y, w, h] = box;
    if (x + w < width - 1) lines.push({ left: x + w - px / 2, top: y, width: px, height: h });
    if (y + h < height - 1) lines.push({ left: x, top: y + h - px / 2, width: w, height: px });
  }
  return (
    <>
      {lines.map((s, i) => (
        <div key={i} style={{ position: "absolute", background: color, ...s }} />
      ))}
    </>
  );
};

// y of the horizontal line between split views closest to the middle, if there is one
const seamY = (seg: Segment | undefined, height: number): number | null => {
  if (!seg || seg.panels.length < 2) return null;
  const ys = seg.panels.map((p) => p.box[1] + p.box[3]).filter((y) => y < height - 1);
  if (!ys.length) return null;
  return ys.reduce((a, b) => (Math.abs(b - height / 2) < Math.abs(a - height / 2) ? b : a));
};

const Title: React.FC<{ data: ClipData; y: number; scale: number }> = ({ data, y, scale }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = data.style;
  const pop = spring({ frame, fps, config: { damping: 14, stiffness: 160 } });
  const fadeOut = s.titleDuration === "intro" ? interpolate(frame, [fps * 2.6, fps * 3], [1, 0], CLAMP) : 1;
  if (fadeOut <= 0) return null;
  return (
    <div style={{ position: "absolute", top: y, left: 0, right: 0, display: "flex", justifyContent: "center" }}>
      <div
        style={{
          background: s.titleBg,
          color: s.titleText,
          fontFamily: `'${s.font}', 'Montserrat', 'Segoe UI Black', 'Arial Black', 'Helvetica Neue', Arial, sans-serif`,
          fontWeight: 900,
          fontSize: 50 * scale,
          padding: `${16 * scale}px ${34 * scale}px`,
          borderRadius: 22 * scale,
          maxWidth: data.width * 0.86,
          textAlign: "center",
          boxShadow: "0 8px 30px rgba(0,0,0,0.35)",
          transform: `translateY(-50%) scale(${0.6 + 0.4 * pop})`,
          opacity: pop * fadeOut,
        }}
      >
        {data.title}
      </div>
    </div>
  );
};

// The largest text size at which the title fits the band in at most 3 lines, measured with the real font, and the
// lines themselves, evened out so the last one isn't a lone word.
const fitTitle = (text: string, family: string, maxW: number, maxH: number, scale: number) => {
  const ctx = document.createElement("canvas").getContext("2d")!;
  const words = text.trim().split(/\s+/);
  const wrap = (width: number) => {
    const lines: string[] = [];
    let cur = "";
    for (const w of words) {
      const next = cur ? `${cur} ${w}` : w;
      if (cur && ctx.measureText(next).width > width) {
        lines.push(cur);
        cur = w;
      } else cur = next;
    }
    return cur ? [...lines, cur] : lines;
  };
  const widest = (lines: string[]) => Math.max(...lines.map((l) => ctx.measureText(l).width));
  let size = 88 * scale;
  for (; ; size -= 2 * scale) {
    ctx.font = `900 ${size}px ${family}`;
    let lines = wrap(maxW);
    if ((lines.length <= 3 && lines.length * size * 1.14 <= maxH && widest(lines) <= maxW) || size <= 20 * scale) {
      for (let w = maxW - 10; w > 0; w -= 10) {
        const tighter = wrap(w);
        if (tighter.length > lines.length || widest(tighter) > w) break;
        lines = tighter;
      }
      return { size, lines };
    }
  }
};

// A picture that drifts slowly while it is up. change "fast": it lands in 4 frames instead of on one.
const MovingPicture: React.FC<{ picture: Picture; box: Rect; grow?: number }> = ({ picture, box, grow }) => {
  const frame = useCurrentFrame() - picture.from;
  const [x, y, w, h] = box;
  const t = interpolate(frame, [0, Math.max(picture.to - picture.from, 1)], [0, 1], CLAMP);
  const land = picture.change === "fast" ? interpolate(frame, [0, 4], [0, 1], CLAMP) : 1;
  const zoom = { in: 1.02 + 0.1 * t, out: 1.12 - 0.1 * t, left: 1.1, right: 1.1, none: 1 }[picture.move];
  const shift = picture.move === "left" ? 4 - 8 * t : picture.move === "right" ? 8 * t - 4 : 0; // % of the width
  const img = (style: React.CSSProperties) => (
    <Img
      src={staticFile(picture.frames ? `${picture.src}/${String(Math.min(frame + 1, picture.frames)).padStart(4, "0")}.png` : picture.src)}
      style={{ width: "100%", height: "100%", objectFit: "cover", objectPosition: picture.focus, ...style }}
    />
  );
  const drift: React.CSSProperties = grow || picture.frames ? {} : {
    transform: `translateX(${shift}%) scale(${zoom * (1.12 - 0.12 * land)})`,
    transformOrigin: shift === 0 && picture.move !== "left" && picture.move !== "right" ? picture.focus : "50% 50%",
  };
  return (
    <div style={{ position: "absolute", left: x, top: y, width: w, height: h, overflow: "hidden", opacity: 0.25 + 0.75 * land, ...(grow ? { transform: `scale(${1 + grow * t})` } : {}) }}>
      {picture.crop ? (
        <div style={{ width: "100%", height: "100%", ...drift }}>
          {img({ transform: `scale(${picture.crop})`, transformOrigin: picture.focus })}
        </div>
      ) : (
        img(drift)
      )}
    </div>
  );
};

const TopicView: React.FC<{ data: ClipData; topic: Topic; scale: number; fontReady: boolean }> = ({
  data,
  topic,
  scale,
  fontReady,
}) => {
  const frame = useCurrentFrame();
  const full = (topic.imageFull ?? []).some(([a, b]) => frame >= a && frame < b);
  const [ix, iy, iw, ih] = full ? [0, 0, data.width, data.height] : topic.imageBox;
  const [bx, by, bw, bh] = topic.bandBox;
  const speakerEnd = topic.speakerBox ? topic.speakerBox[1] + topic.speakerBox[3] : data.height;
  const family = `'${data.style.font}', 'Montserrat', 'Segoe UI Black', 'Arial Black', 'Helvetica Neue', Arial, sans-serif`;
  const { size, lines } = useMemo(
    () => fitTitle(data.title, family, bw - 96 * scale, bh - 32 * scale, scale),
    [data.title, family, bw, bh, scale, fontReady],
  );
  const whole = topic.layout === "full";
  const bandOpacity = topic.noTitle ? 0 : whole && !topic.cover ? interpolate(frame, [data.fps * 2.7, data.fps * 3], [1, 0], CLAMP) : 1;
  const zoom = data.style.zoomOnStatic ? interpolate(frame, [0, data.durationInFrames], [1, 1.06], CLAMP) : 1;
  return (
    <>
      {speakerEnd < data.height && topic.bottom !== "blur" ? (
        <div
          style={{
            position: "absolute",
            left: 0,
            top: speakerEnd - 160 * scale,
            width: data.width,
            height: 162 * scale,
            background: "linear-gradient(to bottom, rgba(0,0,0,0), #000)",
          }}
        />
      ) : null}
      {topic.image && !whole ? (
        <div style={{ position: "absolute", left: ix, top: iy, width: iw, height: ih, overflow: "hidden" }}>
          <Img
            src={staticFile(topic.image)}
            style={{
              width: "100%",
              height: "100%",
              objectFit: "cover",
              objectPosition: topic.imageFocus,
              transform: `scale(${zoom})`,
              transformOrigin: topic.imageFocus,
            }}
          />
        </div>
      ) : null}
      {(topic.images ?? [])
        .filter((p) => frame >= p.from && frame < p.to)
        .map((p, i) => (
          <MovingPicture key={`${p.src}-${p.from}-${i}`} picture={p} box={p.full ? [0, 0, data.width, data.height] : topic.imageBox} grow={p.over ? undefined : topic.imageGrow} />
        ))}
      <div
        style={{
          position: "absolute",
          left: bx,
          top: by,
          width: bw,
          height: bh,
          opacity: bandOpacity,
          background: topic.bandBg,
          color: topic.bandText,
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          fontFamily: family,
          fontWeight: 900,
          fontSize: size,
          lineHeight: 1.14,
          whiteSpace: "nowrap",
        }}
      >
        {lines.map((l, i) => {
          if (!topic.titleMarks) return <div key={i}>{l}</div>;
          const before = lines.slice(0, i).reduce((n, x) => n + x.split(" ").length, 0);
          return (
            <div key={i}>
              {l.split(" ").map((w, j) => (
                <span key={j} style={topic.titleMarks?.[before + j] ? { color: topic.bandHighlight } : undefined}>
                  {j ? " " : ""}
                  {w}
                </span>
              ))}
            </div>
          );
        })}
      </div>
    </>
  );
};

const Captions: React.FC<{ data: ClipData; y: number; scale: number }> = ({ data, y, scale }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = data.style;
  if (s.captionStyle === "none") return null;
  const ms = (frame / fps) * 1000;
  const page = data.pages.find((p) => ms >= p.startMs && ms < p.endMs);
  if (!page) return null;
  const pageFrame = frame - Math.round((page.startMs / 1000) * fps);
  const popIn = spring({ frame: pageFrame, fps, config: { damping: 12, stiffness: 220 }, durationInFrames: 6 });
  let active = -1;
  page.words.forEach((w, i) => {
    if (ms >= w.startMs) active = i;
  });
  const line = s.captionStyle === "line";
  const pop = s.captionStyle === "pop";
  const boxed = s.captionStyle === "boxed";
  const base = s.fontSize * scale * (line ? 0.6 : pop ? 1.2 : 1) * (page.marker ? 0.6 : 1);
  // keep karaoke/pop/boxed captions on one line: shrink a long group to fit the width (wide fonts such as
  // Montserrat Black run out of room before max_caption_chars does). Estimated: ~0.66 em per character.
  const chars = page.words.reduce((n, w) => n + w.text.length, 0);
  // em, between words. The topic format gives more: the outline and the active word's growth both eat into it
  const gap = line ? 0.25 : data.topic ? 0.36 : 0.28;
  const est = base * (chars * 0.66 + Math.max(page.words.length - 1, 0) * gap) * 1.08;
  const left = (data.topic?.safe.left ?? 40) * scale;
  const right = (data.topic?.safe.right ?? 40) * scale;
  const avail = data.width - left - right - (boxed ? 52 * scale : 0);
  const size = line ? base : base * Math.min(1, avail / Math.max(est, 1));
  const stroke = boxed ? 0 : Math.max(2, size * (line ? 0.08 : 0.13));
  const transform = pop
    ? `translateY(-50%) scale(${0.55 + 0.45 * popIn})`
    : `translateY(-50%) scale(${line ? 1 : 0.85 + 0.15 * popIn})`;
  return (
    <div
      style={{
        position: "absolute",
        left,
        right,
        top: s.captionPosition === "auto" && page.y !== undefined ? page.y : y,
        transform,
        display: "flex",
        justifyContent: "center",
      }}
    >
      <div
        style={{
          display: "flex",
          flexWrap: "wrap",
          justifyContent: "center",
          gap: `0 ${size * gap}px`,
          fontFamily: `'${s.font}', 'Montserrat', 'Segoe UI Black', 'Arial Black', 'Helvetica Neue', Arial, sans-serif`,
          fontWeight: 900,
          fontStyle: page.marker ? "italic" : "normal",
          fontSize: size,
          lineHeight: 1.12,
          textAlign: "center",
          textTransform: s.caseMode === "upper" ? "uppercase" : s.caseMode === "lower" ? "lowercase" : "none",
          ...(boxed
            ? { background: "rgba(0,0,0,0.78)", borderRadius: 18 * scale, padding: `${10 * scale}px ${26 * scale}px` }
            : {}),
        }}
      >
        {page.words.map((w, i) => {
          const on = !line && !page.marker && i === active;
          const hot = on || (!line && w.emph);
          const color = hot && !s.monoGrow ? s.activeColor : s.textColor;
          // topic: a long word would grow over its neighbour, so its growth is capped in em, not only in percent
          const room = data.topic ? (s.monoGrow ? 0.24 : 0.16) / Math.max(w.text.length * 0.66, 1) : 1;
          const beat = [0.6, 1, 0.66, 0.33][frame - Math.ceil((w.startMs / 1000) * fps - 1e-6)] ?? 0; // at 30 fps
          const jump = on && s.captionBounce ? beat * Math.min(s.captionBounce, 0.3 / Math.max(w.text.length * 0.66, 1)) : 0;
          const grow = on ? 1 + Math.min(s.monoGrow ? 0.18 : 0.08, room) + jump : 1;
          const glow = hot && s.glow && !s.monoGrow ? `0 0 ${size * 0.28}px ${s.activeColor}` : "";
          const drop = boxed ? "" : `0 ${size * 0.06}px 0 ${s.outlineColor}`;
          return (
            <span
              key={i}
              style={{
                color,
                WebkitTextStroke: stroke ? `${stroke}px ${s.outlineColor}` : undefined,
                paintOrder: "stroke fill",
                textShadow: [glow, drop].filter(Boolean).join(", ") || undefined,
                transform: `scale(${grow})`,
                display: "inline-block",
              }}
            >
              {w.text}
            </span>
          );
        })}
      </div>
    </div>
  );
};

const Watermark: React.FC<{
  src: string;
  position: ClipStyle["watermarkPosition"];
  scale: number;
  safe?: Topic["safe"];
}> = ({ src, position, scale, safe }) => {
  const m = 40 * scale;
  const pos: React.CSSProperties = {
    top: position.startsWith("top") ? (safe ? safe.top * scale : m) : undefined,
    bottom: position.startsWith("bottom") ? (safe ? safe.bottom * scale : m) : undefined,
    left: position.endsWith("left") ? m : undefined,
    right: position.endsWith("right") ? m : undefined,
  };
  return <Img src={staticFile(src)} style={{ position: "absolute", width: 150 * scale, opacity: 0.85, ...pos }} />;
};

// The channel's name, faint and always in the same place. White with a soft dark edge: it reads on any shot.
const WatermarkText: React.FC<{ data: ClipData; captionY: number; scale: number }> = ({ data, captionY, scale }) => {
  const m = data.style.watermarkText!;
  const size = m.size * scale;
  const line = data.style.captionStyle === "line" ? 0.6 : data.style.captionStyle === "pop" ? 1.2 : 1;
  const y = { below_captions: captionY + data.style.fontSize * scale * line * 0.6 + size * 0.75, middle: data.height / 2, bottom: data.height * 0.94 }[
    m.position
  ];
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        right: 0,
        top: y,
        transform: "translateY(-50%)",
        textAlign: "center",
        whiteSpace: "nowrap",
        opacity: m.opacity,
        color: "#fff",
        fontFamily: `'${data.style.font}', 'Montserrat', 'Segoe UI', 'Helvetica Neue', Arial, sans-serif`,
        fontWeight: 900,
        fontSize: size,
        lineHeight: 1,
        letterSpacing: size * 0.02,
        WebkitTextStroke: `${Math.max(1.5, size * 0.08)}px rgba(0,0,0,0.85)`,
        paintOrder: "stroke fill",
        textShadow: `0 0 ${size * 0.15}px #000`,
      }}
    >
      {m.text}
    </div>
  );
};

const ProgressBar: React.FC<{ color: string; scale: number }> = ({ color, scale }) => {
  const frame = useCurrentFrame();
  const { durationInFrames } = useVideoConfig();
  return (
    <div
      style={{
        position: "absolute",
        left: 0,
        bottom: 0,
        height: 10 * scale,
        width: `${(frame / Math.max(durationInFrames - 1, 1)) * 100}%`,
        background: color,
      }}
    />
  );
};

const EndCard: React.FC<{ text: string; data: ClipData; scale: number }> = ({ text, data, scale }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const opacity = interpolate(frame, [0, fps * 0.3], [0, 1], CLAMP);
  return (
    <AbsoluteFill style={{ background: "rgba(0,0,0,0.6)", justifyContent: "center", alignItems: "center", opacity }}>
      <div
        style={{
          color: "#fff",
          fontFamily: `'${data.style.font}', 'Montserrat', 'Segoe UI Black', 'Arial Black', 'Helvetica Neue', Arial, sans-serif`,
          fontWeight: 900,
          fontSize: 84 * scale,
          textAlign: "center",
          padding: 60 * scale,
          WebkitTextStroke: `${8 * scale}px #000`,
          paintOrder: "stroke fill",
        }}
      >
        {text}
      </div>
    </AbsoluteFill>
  );
};

export const Clip: React.FC<ClipProps> = ({ data }) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const s = data.style;
  const fontReady = useFont(s.font);
  const scale = Math.min(data.width, data.height) / 1080;
  const seg = data.segments.find((x) => frame >= x.from && frame < x.to) ?? data.segments[data.segments.length - 1];
  const seam = seamY(seg, data.height);
  const portrait = data.height > data.width;

  const capY = (() => {
    if (s.captionPosition === "top") return data.height * (s.titleShow && s.titlePosition === "top" ? 0.24 : 0.16);
    if (s.captionPosition === "middle") return data.height * 0.5;
    if (s.captionPosition === "bottom") return data.height * 0.84;
    if (seam !== null && portrait) return seam;
    return data.height * (portrait ? 0.8 : 0.84);
  })();
  const titleY = (() => {
    if (s.titlePosition === "bottom") return data.height * 0.93;
    // on the line between split views; with a single view there is no line, so it goes to the top
    if (s.titlePosition === "split" && seam !== null) return seam - s.fontSize * scale * 1.15;
    return data.height * 0.075;
  })();
  // The mark never moves. Captions that dodge faces do, so it goes under the lowest of them; in a topic clip they all share one spot.
  const captionYs = data.pages.flatMap((p) => (p.y === undefined ? [] : [p.y]));
  const markY = captionYs.length ? (data.topic ? captionYs[0] : Math.max(...captionYs)) : capY;
  const fadeF = Math.round((s.fadeMs / 1000) * fps);
  const endFrames = Math.round(fps * 1.5);

  return (
    <AbsoluteFill style={{ background: "#000" }}>
      {data.segments.map((x, i) => (
        <Sequence key={i} from={x.from} durationInFrames={Math.max(x.to - x.from, 1)} name={`${x.layout} ${i}`}>
          {x.panels.map((p, j) => (
            <PanelView
              key={j}
              panel={p}
              data={data}
              trim={x.trim ?? data.startFrame + x.from}
              push={s.zoomOnStatic && !data.topic && x.panels.length === 1 && !p.track && p.mode !== "contain"}
              length={x.to - x.from}
              at={x.from}
            />
          ))}
          <Seams panels={x.panels} px={data.topic?.bottom === "blur" ? 0 : s.seamPx * scale} color={s.seamColor} />
        </Sequence>
      ))}
      {data.src && !data.parts ? (
        <Audio
          src={staticFile(data.src)}
          trimBefore={data.startFrame}
          volume={(f) =>
            fadeF > 0
              ? interpolate(f, [0, fadeF, data.durationInFrames - fadeF, data.durationInFrames], [0, 1, 1, 0], CLAMP)
              : 1
          }
        />
      ) : null}
      {s.music ? <Audio src={staticFile(s.music)} volume={s.musicVolume} loop /> : null}
      {data.topic ? <TopicView data={data} topic={data.topic} scale={scale} fontReady={fontReady} /> : null}
      {s.titleShow && !data.topic ? <Title data={data} y={titleY} scale={scale} /> : null}
      {s.watermarkText?.text ? (
        <WatermarkText data={data} captionY={markY} scale={scale} />
      ) : null}
      <Captions data={data} y={capY} scale={scale} />
      {s.watermark ? <Watermark src={s.watermark} position={s.watermarkPosition} scale={scale} safe={data.topic?.safe} /> : null}
      {s.progressBar ? <ProgressBar color={s.activeColor} scale={scale} /> : null}
      {s.endCard ? (
        <Sequence from={Math.max(data.durationInFrames - endFrames, 0)} durationInFrames={endFrames}>
          <EndCard text={s.endCard} data={data} scale={scale} />
        </Sequence>
      ) : null}
    </AbsoluteFill>
  );
};
