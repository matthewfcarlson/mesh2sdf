/**
 * Deterministic canvas -> video export with WebCodecs: every frame is
 * rendered, wrapped in a VideoFrame with the exact timestamp i/fps and fed to
 * a VideoEncoder; the next frame is rendered only once the encoder has taken
 * the previous one (encodeQueueSize backpressure). Output is muxed with the
 * dependency-free muxers in video-mux.ts. Unlike MediaRecorder this never
 * drops or retimes frames, however slow rendering/encoding is.
 *
 * The config/pacing helpers are pure and Node-testable; encodeCanvasVideo
 * needs a browser with VideoEncoder.
 */

import { MP4Muxer, WebMMuxer, type VideoMuxer } from './video-mux';

export type VideoContainer = 'mp4' | 'webm';

export interface VideoCodecChoice {
  container: VideoContainer;
  /** WebCodecs codec string, e.g. 'avc1.64001f' */
  codec: string;
  /** Human-readable, e.g. 'H.264 (MP4)' */
  label: string;
  config: VideoEncoderConfig;
}

/** Bits per pixel per frame used to scale the bitrate with resolution and fps. */
export const BITS_PER_PIXEL = 0.2;

/** Target bitrate for w x h @ fps, clamped to [1, 60] Mbit/s (720p30 ~ 5.5 Mbit/s). */
export function videoBitrate(width: number, height: number, fps: number): number {
  return Math.round(Math.min(60e6, Math.max(1e6, width * height * fps * BITS_PER_PIXEL)));
}

/** Key frame every ~`seconds` (at least every frame for tiny fps). */
export function keyFrameInterval(fps: number, seconds = 2): number {
  return Math.max(1, Math.round(fps * seconds));
}

/** Exact microsecond timestamp of frame i (WebCodecs uses integer us). */
export function frameTimestampUs(i: number, fps: number): number {
  return Math.round((i * 1e6) / fps);
}

// [level_idc, max frame macroblocks, max macroblocks/s] (H.264 Table A-1)
const AVC_LEVELS: [number, number, number][] = [
  [0x1f, 3600, 108000], [0x20, 5120, 216000], [0x28, 8192, 245760], [0x2a, 8704, 522240],
  [0x32, 22080, 589824], [0x33, 36864, 983040], [0x34, 36864, 2073600],
  [0x3c, 139264, 4177920], [0x3d, 139264, 8355840], [0x3e, 139264, 16711680],
];

/** H.264 High profile codec string with the smallest level that fits. */
export function avcCodecString(width: number, height: number, fps: number): string {
  const mbs = Math.ceil(width / 16) * Math.ceil(height / 16);
  const level = AVC_LEVELS.find(([, f, r]) => mbs <= f && mbs * fps <= r)?.[0] ?? 0x3e;
  return `avc1.6400${level.toString(16).padStart(2, '0')}`;
}

// [level*10, max luma picture size, max luma sample rate] (VP9 levels)
const VP9_LEVELS: [number, number, number][] = [
  [21, 245760, 8294400], [30, 552960, 20736000], [31, 983040, 36864000], [40, 2228224, 83558400],
  [41, 2228224, 160432128], [50, 8912896, 311951360], [51, 8912896, 588251136], [52, 8912896, 1176502272],
  [60, 35651584, 1176502272], [61, 35651584, 2353004544], [62, 35651584, 4706009088],
];

/** VP9 profile 0, 8-bit codec string with the smallest level that fits. */
export function vp9CodecString(width: number, height: number, fps: number): string {
  const size = width * height;
  const level = VP9_LEVELS.find(([, s, r]) => size <= s && size * fps <= r)?.[0] ?? 62;
  return `vp09.00.${String(level).padStart(2, '0')}.08`;
}

/** Candidate encoder configs in preference order: H.264/MP4 (plays everywhere), VP9/WebM, VP8/WebM. */
export function videoCodecCandidates(width: number, height: number, fps: number, bitrate = videoBitrate(width, height, fps)): VideoCodecChoice[] {
  const base = { width, height, bitrate, framerate: fps, bitrateMode: 'variable' as const, latencyMode: 'quality' as const };
  const avc = avcCodecString(width, height, fps);
  const vp9 = vp9CodecString(width, height, fps);
  return [
    { container: 'mp4', codec: avc, label: 'H.264 (MP4)', config: { ...base, codec: avc, avc: { format: 'avc' } } },
    { container: 'webm', codec: vp9, label: 'VP9 (WebM)', config: { ...base, codec: vp9 } },
    { container: 'webm', codec: 'vp8', label: 'VP8 (WebM)', config: { ...base, codec: 'vp8' } },
  ];
}

export type ConfigProbe = (config: VideoEncoderConfig) => Promise<{ supported?: boolean }>;

export const isVideoEncoderAvailable = (): boolean =>
  typeof VideoEncoder !== 'undefined' && typeof VideoFrame !== 'undefined';

/**
 * First candidate the encoder supports (probing with isConfigSupported), or
 * null. `prefer` moves a container to the front.
 */
export async function pickVideoCodec(
  width: number, height: number, fps: number,
  opts: { prefer?: VideoContainer; bitrate?: number; probe?: ConfigProbe } = {}
): Promise<VideoCodecChoice | null> {
  const probe = opts.probe ?? (isVideoEncoderAvailable() ? (c: VideoEncoderConfig) => VideoEncoder.isConfigSupported(c) : null);
  if (!probe) return null;
  let list = videoCodecCandidates(width, height, fps, opts.bitrate);
  if (opts.prefer) list = [...list.filter((c) => c.container === opts.prefer), ...list.filter((c) => c.container !== opts.prefer)];
  for (const c of list) {
    try {
      if ((await probe(c.config)).supported) return c;
    } catch { /* unsupported / invalid config: try the next one */ }
  }
  return null;
}

export function createMuxer(choice: Pick<VideoCodecChoice, 'container' | 'codec'>, width: number, height: number, fps: number): VideoMuxer {
  if (choice.container === 'mp4') return new MP4Muxer({ width, height, fps });
  return new WebMMuxer({ width, height, fps, codecId: choice.codec.startsWith('vp8') ? 'V_VP8' : 'V_VP9' });
}

// ------------------------------------------------------------------ pacing (pure)

export interface EncodeLoopDeps {
  frames: number;
  fps: number;
  /** Frames between forced key frames */
  keyInterval: number;
  /** Draw frame i (sync, or async with the drawing done last) */
  render: (i: number) => void | Promise<void>;
  /** Snapshot the drawn frame and submit it to the encoder */
  submit: (i: number, timestampUs: number, durationUs: number, keyFrame: boolean) => void;
  /** Current encoder queue length (VideoEncoder.encodeQueueSize) */
  queueSize: () => number;
  /** Resolves when the queue may have shrunk (VideoEncoder 'dequeue' event, or a short timer) */
  waitDequeue: () => Promise<void>;
  /** Render the next frame only when queueSize() <= maxQueue (default 0: the previous frame was taken) */
  maxQueue?: number;
  /** Throws (e.g. the encoder's async error) to stop the loop */
  check?: () => void;
  signal?: AbortSignal;
  onProgress?: (frame: number, total: number) => void;
}

const abortError = () => new DOMException('recording aborted', 'AbortError');

/**
 * Render -> submit loop with exact timestamps i/fps and encoder backpressure.
 * Never skips or duplicates a frame; wall-clock time has no influence on the output.
 */
export async function runEncodeLoop(d: EncodeLoopDeps): Promise<void> {
  const n = Math.max(1, Math.floor(d.frames));
  const maxQueue = d.maxQueue ?? 0;
  for (let i = 0; i < n; i++) {
    if (d.signal?.aborted) throw abortError();
    d.check?.();
    await d.render(i);
    const ts = frameTimestampUs(i, d.fps);
    d.submit(i, ts, frameTimestampUs(i + 1, d.fps) - ts, i % d.keyInterval === 0);
    d.onProgress?.(i + 1, n);
    while (d.queueSize() > maxQueue) {
      if (d.signal?.aborted) throw abortError();
      d.check?.();
      await d.waitDequeue();
    }
  }
  d.check?.();
}

// ------------------------------------------------------------------ browser encoder

export interface EncodeVideoOptions {
  frames: number;
  fps: number;
  /** Override the resolution-scaled bitrate */
  bitrate?: number;
  prefer?: VideoContainer;
  /** Pre-picked codec (from pickVideoCodec); probed here when omitted */
  codec?: VideoCodecChoice;
  keyFrameSeconds?: number;
  maxQueue?: number;
  signal?: AbortSignal;
  onProgress?: (frame: number, total: number) => void;
}

export interface EncodedVideo {
  blob: Blob;
  codec: VideoCodecChoice;
  frames: number;
  /** Seconds of video */
  duration: number;
  /** Wall-clock seconds spent rendering + encoding */
  encodeSeconds: number;
}

/**
 * Render and encode `frames` frames of `canvas` (whose size is the video
 * size). `renderFrame(i)` must leave frame i in the canvas when it returns;
 * the VideoFrame is created in the same task, which WebGPU canvases need.
 */
export async function encodeCanvasVideo(
  canvas: HTMLCanvasElement,
  options: EncodeVideoOptions,
  renderFrame: (index: number) => void | Promise<void>
): Promise<EncodedVideo> {
  const { width, height } = canvas;
  const fps = options.fps;
  const codec = options.codec ?? await pickVideoCodec(width, height, fps, { prefer: options.prefer, bitrate: options.bitrate });
  if (!codec) throw new Error('VideoEncoder: no supported codec (H.264 / VP9 / VP8)');
  const muxer = createMuxer(codec, width, height, fps);
  let failure: unknown = null;
  const encoder = new VideoEncoder({
    output: (chunk, meta) => {
      try {
        if (meta?.decoderConfig?.description) {
          const desc = meta.decoderConfig.description;
          muxer.setDecoderConfig(ArrayBuffer.isView(desc)
            ? new Uint8Array(desc.buffer, desc.byteOffset, desc.byteLength).slice()
            : new Uint8Array(desc).slice());
        }
        const data = new Uint8Array(chunk.byteLength);
        chunk.copyTo(data);
        muxer.addFrame(data, chunk.timestamp, chunk.type === 'key');
      } catch (e) { failure ??= e; }
    },
    error: (e) => { failure ??= e; },
  });
  const t0 = performance.now();
  const frames = Math.max(1, Math.floor(options.frames));
  try {
    encoder.configure(codec.config);
    await runEncodeLoop({
      frames, fps, keyInterval: keyFrameInterval(fps, options.keyFrameSeconds ?? 2),
      render: renderFrame,
      submit: (_i, timestamp, duration, keyFrame) => {
        const frame = new VideoFrame(canvas, { timestamp, duration, alpha: 'discard' });
        try { encoder.encode(frame, { keyFrame }); } finally { frame.close(); }
      },
      queueSize: () => encoder.encodeQueueSize,
      waitDequeue: () => new Promise<void>((resolve) => {
        const done = () => { clearTimeout(timer); encoder.removeEventListener('dequeue', done); resolve(); };
        const timer = setTimeout(done, 5);
        encoder.addEventListener('dequeue', done);
      }),
      maxQueue: options.maxQueue,
      check: () => { if (failure) throw failure; },
      signal: options.signal,
      onProgress: options.onProgress,
    });
    await encoder.flush();
    if (failure) throw failure;
  } finally {
    if (encoder.state !== 'closed') encoder.close();
  }
  if (muxer.frameCount !== frames) throw new Error(`encoder produced ${muxer.frameCount} of ${frames} frames`);
  const blob = new Blob(muxer.finalize() as Uint8Array<ArrayBuffer>[], { type: muxer.mimeType });
  return { blob, codec, frames, duration: frames / fps, encodeSeconds: (performance.now() - t0) / 1000 };
}
