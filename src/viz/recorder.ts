/**
 * Animation recording utilities, independent of any renderer:
 *   FrameSequencer  pure per-frame schedule (build step, blend, camera angles)
 *   recordCanvas    MediaRecorder + canvas.captureStream -> WebM/MP4 Blob (real-time
 *                   fallback; exact WebCodecs export lives in video-encode.ts)
 *   captureFramesPNG  one PNG Blob per frame (+ createZip for a store-only .zip)
 *   downloadBlob
 */

export type EasingName = 'linear' | 'easeIn' | 'easeOut' | 'easeInOut';
export type Easing = EasingName | ((t: number) => number);

export const EASINGS: Record<EasingName, (t: number) => number> = {
  linear: (t) => t,
  easeIn: (t) => t * t * t,
  easeOut: (t) => 1 - (1 - t) ** 3,
  easeInOut: (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2),
};

export interface SequenceOptions {
  /** Number of build steps (e.g. primitives); each step animates blend 0 -> 1. Default 1 */
  steps?: number;
  /** Frames for each step's transition (default 30) */
  framesPerStep?: number;
  /** Frames rate used to convert seconds (default 30) */
  fps?: number;
  /** Hold after each step's transition, seconds (default 0.5) */
  holdSeconds?: number;
  /** Extra hold after the last step, seconds (default 1) */
  finalHoldSeconds?: number;
  /** Hold before the first step (blend 0 of step 0), seconds (default 0) */
  leadInSeconds?: number;
  /** Camera spin, degrees per second; ignored when spinTotalDegrees is set (default 0) */
  spinDegreesPerSecond?: number;
  /** Total azimuth sweep over the whole sequence, e.g. 360 for a seamless loop */
  spinTotalDegrees?: number;
  /** Easing of the azimuth sweep over the whole sequence (default linear) */
  spinEasing?: Easing;
  startAzimuth?: number;
  elevation?: number;
  /** Elevation oscillation amplitude in degrees, one period per sequence (default 0) */
  elevationWobble?: number;
  /** Easing of each step's blend (default easeInOut) */
  easing?: Easing;
}

export interface SequenceFrame {
  index: number;
  /** Seconds since the start */
  time: number;
  /** Build step being shown, 0..steps-1 */
  stepIndex: number;
  /** Eased progress of `stepIndex`, 0..1 (1 during holds) */
  blend: number;
  /** Degrees */
  azimuth: number;
  elevation: number;
}

const ease = (e: Easing | undefined, fallback: EasingName) => (typeof e === 'function' ? e : EASINGS[e ?? fallback]);
const clamp01 = (t: number) => Math.max(0, Math.min(1, t));

/**
 * Deterministic frame schedule: [lead-in] then per step [transition frames,
 * hold frames], then the final hold. Each step's blend runs eased from 0 at
 * its first transition frame to 1 at its last one.
 */
export class FrameSequencer {
  readonly steps: number;
  readonly fps: number;
  readonly framesPerStep: number;
  readonly holdFrames: number;
  readonly finalHoldFrames: number;
  readonly leadInFrames: number;
  readonly frameCount: number;
  private readonly opts: SequenceOptions;

  constructor(opts: SequenceOptions = {}) {
    this.opts = opts;
    this.steps = Math.max(0, Math.floor(opts.steps ?? 1));
    this.fps = opts.fps ?? 30;
    if (!(this.fps > 0)) throw new Error('fps must be positive');
    this.framesPerStep = Math.max(1, Math.round(opts.framesPerStep ?? 30));
    this.holdFrames = Math.max(0, Math.round((opts.holdSeconds ?? 0.5) * this.fps));
    this.finalHoldFrames = Math.max(0, Math.round((opts.finalHoldSeconds ?? 1) * this.fps));
    this.leadInFrames = Math.max(0, Math.round((opts.leadInSeconds ?? 0) * this.fps));
    const perStep = this.framesPerStep + this.holdFrames;
    this.frameCount = Math.max(1, this.leadInFrames + this.steps * perStep + this.finalHoldFrames);
  }

  /** Duration in seconds (frameCount / fps). */
  get duration(): number {
    return this.frameCount / this.fps;
  }

  frameAt(index: number): SequenceFrame {
    const i = Math.max(0, Math.min(this.frameCount - 1, Math.floor(index)));
    const o = this.opts;
    const stepEase = ease(o.easing, 'easeInOut');
    let stepIndex = 0, blend = 0;
    if (this.steps > 0) {
      const k = i - this.leadInFrames;
      const perStep = this.framesPerStep + this.holdFrames;
      if (k < 0) {
        stepIndex = 0; blend = 0;
      } else if (k >= this.steps * perStep) {
        stepIndex = this.steps - 1; blend = 1;
      } else {
        stepIndex = Math.floor(k / perStep);
        const f = k - stepIndex * perStep;
        blend = f >= this.framesPerStep ? 1
          : this.framesPerStep === 1 ? 1
          : clamp01(stepEase(f / (this.framesPerStep - 1)));
      }
    }
    const time = i / this.fps;
    // Seamless loops: the sweep reaches spinTotalDegrees one frame after the end.
    const u = i / this.frameCount;
    const start = o.startAzimuth ?? 0;
    const azimuth = o.spinTotalDegrees != null
      ? start + o.spinTotalDegrees * ease(o.spinEasing, 'linear')(u)
      : start + (o.spinDegreesPerSecond ?? 0) * time;
    const elevation = (o.elevation ?? 20) + (o.elevationWobble ?? 0) * Math.sin(2 * Math.PI * u);
    return { index: i, time, stepIndex, blend, azimuth, elevation };
  }

  frames(): SequenceFrame[] {
    return Array.from({ length: this.frameCount }, (_, i) => this.frameAt(i));
  }
}

// ------------------------------------------------------------------ video

export interface RecordOptions {
  /** Number of frames to record */
  frames: number;
  fps?: number;
  /** Preferred container/codec; falls back through VIDEO_MIME_CANDIDATES */
  mimeType?: string;
  /** videoBitsPerSecond (default 8e6) */
  bitrate?: number;
  /** Abort recording */
  signal?: AbortSignal;
  onProgress?: (frame: number, total: number) => void;
}

export const VIDEO_MIME_CANDIDATES = [
  'video/webm;codecs=vp9',
  'video/webm;codecs=vp8',
  'video/webm',
  'video/mp4;codecs=avc1',
  'video/mp4',
];

/** First supported MediaRecorder mime type, preferring `preferred`. */
export function pickVideoMimeType(preferred?: string, isSupported?: (t: string) => boolean): string | null {
  const check = isSupported ?? ((t: string) => typeof MediaRecorder !== 'undefined' && MediaRecorder.isTypeSupported(t));
  for (const t of preferred ? [preferred, ...VIDEO_MIME_CANDIDATES] : VIDEO_MIME_CANDIDATES) {
    if (check(t)) return t;
  }
  return null;
}

const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, Math.max(0, ms)));

/**
 * Record `options.frames` frames of a canvas. `renderFrame(i)` must draw frame i
 * (it may be async, e.g. await device.queue.onSubmittedWorkDone()). Frames
 * are pushed with track.requestFrame() (captureStream(0)): the request is
 * armed just before each render, so the canvas presentation that follows the
 * render is the one captured,
 * and paced in real time at `fps` so MediaRecorder's wall-clock timestamps
 * match the intended frame rate; frames that take longer than 1/fps to render
 * stretch the video accordingly. Browsers without requestFrame fall back to
 * captureStream(fps) with the same pacing.
 */
export async function recordCanvas(
  canvas: HTMLCanvasElement,
  options: RecordOptions,
  renderFrame: (index: number) => void | Promise<void>
): Promise<Blob> {
  const frameCount = Math.max(1, Math.floor(options.frames));
  const fps = options.fps ?? 30;
  const mimeType = pickVideoMimeType(options.mimeType);
  if (!mimeType) throw new Error('MediaRecorder: no supported video mime type');
  const manual = typeof CanvasCaptureMediaStreamTrack !== 'undefined'
    && 'requestFrame' in CanvasCaptureMediaStreamTrack.prototype;
  const stream = canvas.captureStream(manual ? 0 : fps);
  const track = stream.getVideoTracks()[0] as CanvasCaptureMediaStreamTrack;
  const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: options.bitrate ?? 8e6 });
  const chunks: Blob[] = [];
  recorder.ondataavailable = (e) => { if (e.data.size) chunks.push(e.data); };
  const stopped = new Promise<void>((resolve, reject) => {
    recorder.onstop = () => resolve();
    recorder.onerror = (e) => reject((e as ErrorEvent).error ?? new Error('MediaRecorder error'));
  });

  recorder.start();
  const frameMs = 1000 / fps;
  const t0 = performance.now();
  try {
    for (let i = 0; i < frameCount; i++) {
      if (options.signal?.aborted) throw new DOMException('recording aborted', 'AbortError');
      // Chrome captures on the canvas's next presentation after requestFrame(),
      // so arm it before drawing (arming after an awaited render would capture
      // the following frame instead and lose the last one).
      if (manual) track.requestFrame();
      await renderFrame(i);
      options.onProgress?.(i + 1, frameCount);
      await sleep(t0 + (i + 1) * frameMs - performance.now());
    }
  } finally {
    if (recorder.state !== 'inactive') recorder.stop();
    await stopped.catch(() => {});
    stream.getTracks().forEach((t) => t.stop());
  }
  return new Blob(chunks, { type: mimeType.split(';')[0] });
}

/**
 * Render frames one by one and snapshot each as a PNG Blob. The snapshot is
 * taken synchronously after `renderFrame` returns (in the same task, which
 * WebGPU canvases need), so `renderFrame` should submit its GPU work and
 * return; awaiting inside it is fine as long as drawing happens last.
 */
export async function captureFramesPNG(
  canvas: HTMLCanvasElement,
  options: { frames: number; signal?: AbortSignal; onProgress?: (frame: number, total: number) => void },
  renderFrame: (index: number) => void | Promise<void>
): Promise<Blob[]> {
  const frameCount = Math.max(0, Math.floor(options.frames));
  const out: Blob[] = [];
  for (let i = 0; i < frameCount; i++) {
    if (options.signal?.aborted) throw new DOMException('capture aborted', 'AbortError');
    await renderFrame(i);
    const blob = await new Promise<Blob | null>((r) => canvas.toBlob(r, 'image/png'));
    if (!blob) throw new Error(`failed to encode frame ${i}`);
    out.push(blob);
    options.onProgress?.(i + 1, frameCount);
  }
  return out;
}

/** Trigger a browser download of `blob`. */
export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}

/** Zero-padded frame file name, e.g. frameName(7, 120) = 'frame-007.png'. */
export function frameName(i: number, total: number, prefix = 'frame-', ext = '.png'): string {
  return prefix + String(i).padStart(Math.max(3, String(Math.max(0, total - 1)).length), '0') + ext;
}

// ------------------------------------------------------------------ zip (store only)

let CRC_TABLE: Uint32Array | null = null;
export function crc32(data: Uint8Array): number {
  if (!CRC_TABLE) {
    CRC_TABLE = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      CRC_TABLE[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (let i = 0; i < data.length; i++) c = CRC_TABLE[(c ^ data[i]) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

export interface ZipEntry {
  name: string;
  data: Uint8Array;
}

/**
 * Minimal store-only (no compression) ZIP writer; PNGs are already
 * compressed. No ZIP64: total size must stay below 4 GiB, < 65535 entries.
 */
export function createZip(entries: ZipEntry[], date = new Date(1980, 0, 1)): Uint8Array {
  const enc = new TextEncoder();
  const dosTime = (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1);
  const dosDate = ((Math.max(1980, date.getFullYear()) - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate();
  const locals: Uint8Array[] = [];
  const centrals: Uint8Array[] = [];
  let offset = 0;
  for (const e of entries) {
    const name = enc.encode(e.name);
    const crc = crc32(e.data);
    const lh = new DataView(new ArrayBuffer(30));
    lh.setUint32(0, 0x04034b50, true);
    lh.setUint16(4, 20, true); // version needed
    lh.setUint16(6, 0x0800, true); // UTF-8 names
    lh.setUint16(8, 0, true); // stored
    lh.setUint16(10, dosTime, true);
    lh.setUint16(12, dosDate, true);
    lh.setUint32(14, crc, true);
    lh.setUint32(18, e.data.length, true);
    lh.setUint32(22, e.data.length, true);
    lh.setUint16(26, name.length, true);
    lh.setUint16(28, 0, true);
    locals.push(new Uint8Array(lh.buffer), name, e.data);

    const ch = new DataView(new ArrayBuffer(46));
    ch.setUint32(0, 0x02014b50, true);
    ch.setUint16(4, 20, true);
    ch.setUint16(6, 20, true);
    ch.setUint16(8, 0x0800, true);
    ch.setUint16(10, 0, true);
    ch.setUint16(12, dosTime, true);
    ch.setUint16(14, dosDate, true);
    ch.setUint32(16, crc, true);
    ch.setUint32(20, e.data.length, true);
    ch.setUint32(24, e.data.length, true);
    ch.setUint16(28, name.length, true);
    ch.setUint32(42, offset, true);
    centrals.push(new Uint8Array(ch.buffer), name);
    offset += 30 + name.length + e.data.length;
  }
  const cdSize = centrals.reduce((s, c) => s + c.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, entries.length, true);
  end.setUint16(10, entries.length, true);
  end.setUint32(12, cdSize, true);
  end.setUint32(16, offset, true);
  const parts = [...locals, ...centrals, new Uint8Array(end.buffer)];
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

/** Zip PNG frame blobs as frame-000.png, frame-001.png, ... */
export async function zipFrames(frames: Blob[], prefix = 'frame-'): Promise<Blob> {
  const entries: ZipEntry[] = [];
  for (let i = 0; i < frames.length; i++) {
    entries.push({ name: frameName(i, frames.length, prefix), data: new Uint8Array(await frames[i].arrayBuffer()) });
  }
  return new Blob([createZip(entries) as Uint8Array<ArrayBuffer>], { type: 'application/zip' });
}
