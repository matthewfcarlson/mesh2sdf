/**
 * Minimal, dependency-free video muxers for WebCodecs output (pure, Node-testable):
 *   WebMMuxer  VP8 / VP9 elementary frames -> WebM (Matroska subset with SeekHead, Cues, Duration)
 *   MP4Muxer   H.264 'avc' (length-prefixed NALUs + avcC) -> progressive MP4 with moov before mdat
 * Both buffer every frame in memory and build the file in finalize(), so all
 * sizes, offsets and the duration are known up front (no seeking/patching).
 * Timestamps are microseconds (WebCodecs convention); frames must be added
 * in decode order with strictly increasing timestamps (no B-frames).
 */

export interface MuxFrame {
  data: Uint8Array;
  /** Microseconds */
  timestamp: number;
  keyFrame: boolean;
}

export interface VideoMuxer {
  readonly mimeType: string;
  readonly extension: string;
  addFrame(data: Uint8Array, timestampUs: number, keyFrame: boolean): void;
  /** Codec-specific decoder configuration (avcC for H.264); ignored by WebM. */
  setDecoderConfig(description: Uint8Array | undefined): void;
  readonly frameCount: number;
  /** Build the file; the parts concatenate to the complete file (pass them to `new Blob(parts)`). */
  finalize(): Uint8Array[];
}

export interface MuxerOptions {
  width: number;
  height: number;
  fps: number;
}

abstract class BaseMuxer {
  protected frames: MuxFrame[] = [];
  constructor(protected readonly opts: MuxerOptions) {
    if (!(opts.fps > 0)) throw new Error('fps must be positive');
    if (!(opts.width > 0 && opts.height > 0)) throw new Error('invalid video size');
  }
  get frameCount(): number { return this.frames.length; }
  addFrame(data: Uint8Array, timestampUs: number, keyFrame: boolean): void {
    if (!Number.isFinite(timestampUs) || timestampUs < 0) throw new Error(`invalid timestamp ${timestampUs}`);
    const prev = this.frames[this.frames.length - 1];
    if (prev && timestampUs <= prev.timestamp) throw new Error(`non-increasing timestamp ${timestampUs} after ${prev.timestamp}`);
    if (!prev && !keyFrame) throw new Error('first frame must be a key frame');
    this.frames.push({ data, timestamp: timestampUs, keyFrame });
  }
  /** Duration in microseconds: last timestamp + one frame. */
  protected durationUs(): number {
    const n = this.frames.length;
    if (!n) return 0;
    const period = 1e6 / this.opts.fps;
    const last = this.frames[n - 1].timestamp;
    // frames on the uniform i/fps grid (integer-us rounded): use the exact n/fps
    return Math.abs(last - (n - 1) * period) < 1 ? n * period : last + period;
  }
}

// ------------------------------------------------------------------ EBML / WebM

/** EBML element ids used here (ids include their length marker bits). */
export const EBML_ID = {
  EBML: 0x1a45dfa3, EBMLVersion: 0x4286, EBMLReadVersion: 0x42f7, EBMLMaxIDLength: 0x42f2, EBMLMaxSizeLength: 0x42f3,
  DocType: 0x4282, DocTypeVersion: 0x4287, DocTypeReadVersion: 0x4285,
  Segment: 0x18538067, SeekHead: 0x114d9b74, Seek: 0x4dbb, SeekID: 0x53ab, SeekPosition: 0x53ac,
  Info: 0x1549a966, TimestampScale: 0x2ad7b1, Duration: 0x4489, MuxingApp: 0x4d80, WritingApp: 0x5741,
  Tracks: 0x1654ae6b, TrackEntry: 0xae, TrackNumber: 0xd7, TrackUID: 0x73c5, TrackType: 0x83, FlagLacing: 0x9c,
  CodecID: 0x86, DefaultDuration: 0x23e383, Video: 0xe0, PixelWidth: 0xb0, PixelHeight: 0xba,
  Cluster: 0x1f43b675, Timestamp: 0xe7, SimpleBlock: 0xa3,
  Cues: 0x1c53bb6b, CuePoint: 0xbb, CueTime: 0xb3, CueTrackPositions: 0xb7, CueTrack: 0xf7, CueClusterPosition: 0xf1,
} as const;

type Ebml = Uint8Array;

function idBytes(id: number): Uint8Array {
  const n = id >= 0x1000000 ? 4 : id >= 0x10000 ? 3 : id >= 0x100 ? 2 : 1;
  const out = new Uint8Array(n);
  for (let i = 0; i < n; i++) out[i] = (id >>> (8 * (n - 1 - i))) & 0xff;
  return out;
}

/** EBML variable-length size; `width` forces a byte length (1..8). */
export function vint(value: number, width?: number): Uint8Array {
  let n = width ?? 1;
  if (width === undefined) while (n < 8 && value >= 2 ** (7 * n) - 1) n++;
  if (value >= 2 ** (7 * n) - 1) throw new Error(`vint ${value} does not fit in ${n} bytes`);
  const out = new Uint8Array(n);
  let v = value;
  for (let i = n - 1; i >= 0; i--) { out[i] = v % 256; v = Math.floor(v / 256); }
  out[0] |= 1 << (8 - n);
  return out;
}

function concat(parts: Uint8Array[]): Uint8Array {
  const out = new Uint8Array(parts.reduce((s, p) => s + p.length, 0));
  let o = 0;
  for (const p of parts) { out.set(p, o); o += p.length; }
  return out;
}

function el(id: number, ...children: Uint8Array[]): Ebml {
  const body = concat(children);
  return concat([idBytes(id), vint(body.length), body]);
}

/** Unsigned integer element, minimal width unless `width` is given. */
function uintEl(id: number, value: number, width?: number): Ebml {
  let n = width ?? 1;
  if (width === undefined) while (n < 8 && value >= 2 ** (8 * n)) n++;
  const b = new Uint8Array(n);
  let v = value;
  for (let i = n - 1; i >= 0; i--) { b[i] = v % 256; v = Math.floor(v / 256); }
  return el(id, b);
}

function floatEl(id: number, value: number): Ebml {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setFloat64(0, value);
  return el(id, b);
}

const strEl = (id: number, s: string): Ebml => el(id, new TextEncoder().encode(s));

export interface WebMOptions extends MuxerOptions {
  /** 'V_VP9' | 'V_VP8' (Matroska codec ids) */
  codecId: 'V_VP9' | 'V_VP8';
}

const WRITING_APP = 'mesh2sdf';
/** Matroska TimestampScale: 1 ms ticks (the WebM convention). */
export const WEBM_TIMESTAMP_SCALE_NS = 1_000_000;

/**
 * WebM writer. Layout: EBML header, Segment(SeekHead, Info, Tracks,
 * Cluster..., Cues). A cluster starts at every key frame (and before the
 * int16 relative-timestamp limit); each cluster gets a CuePoint. Timestamps
 * are rounded to whole milliseconds; DefaultDuration carries the exact frame
 * period in nanoseconds.
 */
export class WebMMuxer extends BaseMuxer implements VideoMuxer {
  readonly mimeType = 'video/webm';
  readonly extension = 'webm';
  constructor(private readonly wopts: WebMOptions) { super(wopts); }
  setDecoderConfig(): void { /* VP8/VP9 need no CodecPrivate */ }

  finalize(): Uint8Array[] {
    if (!this.frames.length) throw new Error('no frames to mux');
    const { width, height, fps, codecId } = this.wopts;
    const ms = (us: number) => Math.round(us / 1000);
    const header = el(EBML_ID.EBML,
      uintEl(EBML_ID.EBMLVersion, 1), uintEl(EBML_ID.EBMLReadVersion, 1),
      uintEl(EBML_ID.EBMLMaxIDLength, 4), uintEl(EBML_ID.EBMLMaxSizeLength, 8),
      strEl(EBML_ID.DocType, 'webm'), uintEl(EBML_ID.DocTypeVersion, 4), uintEl(EBML_ID.DocTypeReadVersion, 2));
    const info = el(EBML_ID.Info,
      uintEl(EBML_ID.TimestampScale, WEBM_TIMESTAMP_SCALE_NS),
      floatEl(EBML_ID.Duration, this.durationUs() / 1000),
      strEl(EBML_ID.MuxingApp, WRITING_APP), strEl(EBML_ID.WritingApp, WRITING_APP));
    const tracks = el(EBML_ID.Tracks, el(EBML_ID.TrackEntry,
      uintEl(EBML_ID.TrackNumber, 1), uintEl(EBML_ID.TrackUID, 1), uintEl(EBML_ID.TrackType, 1),
      uintEl(EBML_ID.FlagLacing, 0), strEl(EBML_ID.CodecID, codecId),
      uintEl(EBML_ID.DefaultDuration, Math.round(1e9 / fps)),
      el(EBML_ID.Video, uintEl(EBML_ID.PixelWidth, width), uintEl(EBML_ID.PixelHeight, height))));

    // Clusters
    const clusters: Uint8Array[] = [];
    const clusterTimes: number[] = [];
    let blocks: Uint8Array[] = [];
    let clusterMs = -1;
    const flush = () => {
      if (clusterMs < 0) return;
      const ts = uintEl(EBML_ID.Timestamp, clusterMs);
      const size = ts.length + blocks.reduce((s, b) => s + b.length, 0);
      clusters.push(idBytes(EBML_ID.Cluster), vint(size), ts, ...blocks);
      clusterTimes.push(clusterMs);
      blocks = [];
    };
    const clusterStarts: number[] = []; // index into `clusters` where each cluster's id begins
    for (const f of this.frames) {
      const t = ms(f.timestamp);
      if (clusterMs < 0 || f.keyFrame || t - clusterMs > 32000) {
        flush();
        clusterStarts.push(clusters.length);
        clusterMs = t;
      }
      // SimpleBlock: track vint, int16 relative timestamp, flags (0x80 = key frame)
      const head = new Uint8Array(4);
      head[0] = 0x81;
      new DataView(head.buffer).setInt16(1, t - clusterMs);
      head[3] = f.keyFrame ? 0x80 : 0;
      blocks.push(idBytes(EBML_ID.SimpleBlock), vint(4 + f.data.length), head, f.data);
    }
    flush();

    // Offsets relative to the Segment data start. SeekPosition / CueClusterPosition use
    // fixed 8-byte integers so the SeekHead/Cues sizes do not depend on the values.
    const seekEntry = (id: number, pos: number) =>
      el(EBML_ID.Seek, el(EBML_ID.SeekID, idBytes(id)), uintEl(EBML_ID.SeekPosition, pos, 8));
    const seekHeadSize = el(EBML_ID.SeekHead, seekEntry(EBML_ID.Info, 0), seekEntry(EBML_ID.Tracks, 0), seekEntry(EBML_ID.Cues, 0)).length;
    const infoPos = seekHeadSize;
    const tracksPos = infoPos + info.length;
    const clustersPos = tracksPos + tracks.length;
    const partOffsets: number[] = [];
    let acc = clustersPos;
    for (const p of clusters) { partOffsets.push(acc); acc += p.length; }
    const cuesPos = acc;
    const cues = el(EBML_ID.Cues, ...clusterStarts.map((start, k) => el(EBML_ID.CuePoint,
      uintEl(EBML_ID.CueTime, clusterTimes[k]),
      el(EBML_ID.CueTrackPositions, uintEl(EBML_ID.CueTrack, 1), uintEl(EBML_ID.CueClusterPosition, partOffsets[start], 8)))));
    const seekHead = el(EBML_ID.SeekHead, seekEntry(EBML_ID.Info, infoPos), seekEntry(EBML_ID.Tracks, tracksPos), seekEntry(EBML_ID.Cues, cuesPos));
    const segmentSize = cuesPos + cues.length;
    return [header, idBytes(EBML_ID.Segment), vint(segmentSize, 8), seekHead, info, tracks, ...clusters, cues];
  }
}

// ------------------------------------------------------------------ MP4 (ISO BMFF)

function u32(v: number): Uint8Array { const b = new Uint8Array(4); new DataView(b.buffer).setUint32(0, v); return b; }
function u16(v: number): Uint8Array { const b = new Uint8Array(2); new DataView(b.buffer).setUint16(0, v); return b; }
const fourcc = (s: string) => new TextEncoder().encode(s);
const zeros = (n: number) => new Uint8Array(n);

function box(type: string, ...children: Uint8Array[]): Uint8Array {
  const body = concat(children);
  return concat([u32(8 + body.length), fourcc(type), body]);
}
const fullBox = (type: string, version: number, flags: number, ...children: Uint8Array[]) =>
  box(type, u32(((version & 0xff) << 24) | (flags & 0xffffff)), ...children);

const MATRIX = concat([u32(0x00010000), u32(0), u32(0), u32(0), u32(0x00010000), u32(0), u32(0), u32(0), u32(0x40000000)]);

/**
 * Progressive MP4 writer for H.264 in 'avc' format (WebCodecs
 * `avc: { format: 'avc' }`): ftyp, moov (one video track, all samples in one
 * chunk), mdat. Media timescale is 90 kHz, so 24/30/60 fps frame periods
 * are exact integers.
 */
export class MP4Muxer extends BaseMuxer implements VideoMuxer {
  static readonly TIMESCALE = 90000;
  readonly mimeType = 'video/mp4';
  readonly extension = 'mp4';
  private avcC: Uint8Array | null = null;
  setDecoderConfig(description: Uint8Array | undefined): void {
    if (description && description.length) this.avcC = description;
  }

  /** Per-sample timestamps and durations in TIMESCALE ticks. */
  sampleTimes(): { ts: number[]; durations: number[]; total: number } {
    const T = MP4Muxer.TIMESCALE;
    const ts = this.frames.map((f) => Math.round((f.timestamp * T) / 1e6));
    const total = Math.round((this.durationUs() * T) / 1e6);
    const durations = ts.map((t, i) => (i + 1 < ts.length ? ts[i + 1] : total) - t);
    return { ts, durations, total };
  }

  finalize(): Uint8Array[] {
    if (!this.frames.length) throw new Error('no frames to mux');
    if (!this.avcC) throw new Error('MP4: missing avcC decoder configuration');
    const { width, height } = this.opts;
    const T = MP4Muxer.TIMESCALE;
    const { ts, durations, total } = this.sampleTimes();
    const ftyp = box('ftyp', fourcc('isom'), u32(0x200), fourcc('isom'), fourcc('iso2'), fourcc('avc1'), fourcc('mp41'));
    const mdatSize = 8 + this.frames.reduce((s, f) => s + f.data.length, 0);
    if (mdatSize > 0xffffffff) throw new Error('MP4 larger than 4 GiB is not supported');

    // stts: run-length (count, delta)
    const stts: [number, number][] = [];
    for (const d of durations) {
      const last = stts[stts.length - 1];
      if (last && last[1] === d) last[0]++; else stts.push([1, d]);
    }
    const keys = this.frames.map((f, i) => (f.keyFrame ? i + 1 : 0)).filter((k) => k > 0);
    const startPts = ts[0];
    const moov = (chunkOffset: number) => box('moov',
      fullBox('mvhd', 0, 0, u32(0), u32(0), u32(T), u32(total), u32(0x00010000), u16(0x0100), zeros(10), MATRIX, zeros(24), u32(2)),
      box('trak',
        fullBox('tkhd', 0, 3, u32(0), u32(0), u32(1), u32(0), u32(total), zeros(8), u16(0), u16(0), u16(0), u16(0), MATRIX,
          u32(width * 65536), u32(height * 65536)),
        ...(startPts > 0 ? [box('edts', fullBox('elst', 0, 0, u32(1), u32(total - startPts), u32(startPts), u32(0x00010000)))] : []),
        box('mdia',
          fullBox('mdhd', 0, 0, u32(0), u32(0), u32(T), u32(total), u16(0x55c4), u16(0)),
          fullBox('hdlr', 0, 0, u32(0), fourcc('vide'), zeros(12), fourcc('VideoHandler\0')),
          box('minf',
            fullBox('vmhd', 0, 1, zeros(8)),
            box('dinf', fullBox('dref', 0, 0, u32(1), fullBox('url ', 0, 1))),
            box('stbl',
              fullBox('stsd', 0, 0, u32(1), box('avc1',
                zeros(6), u16(1), zeros(16), u16(width), u16(height), u32(0x00480000), u32(0x00480000), u32(0), u16(1),
                zeros(32), u16(0x0018), u16(0xffff), box('avcC', this.avcC!))),
              fullBox('stts', 0, 0, u32(stts.length), ...stts.flatMap(([c, d]) => [u32(c), u32(d)])),
              fullBox('stss', 0, 0, u32(keys.length), ...keys.map(u32)),
              fullBox('stsc', 0, 0, u32(1), u32(1), u32(this.frames.length), u32(1)),
              fullBox('stsz', 0, 0, u32(0), u32(this.frames.length), ...this.frames.map((f) => u32(f.data.length))),
              fullBox('stco', 0, 0, u32(1), u32(chunkOffset)))))));
    const moovSize = moov(0).length;
    const mdatData = ftyp.length + moovSize + 8;
    return [ftyp, moov(mdatData), u32(mdatSize), fourcc('mdat'), ...this.frames.map((f) => f.data)];
  }
}

/** Concatenate muxer output parts (tests / Node). */
export const joinParts = concat;
