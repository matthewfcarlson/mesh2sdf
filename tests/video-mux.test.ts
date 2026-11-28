import { describe, expect, it } from 'vitest';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { EBML_ID, MP4Muxer, WebMMuxer, joinParts, vint } from '../src/viz/video-mux';
import { frameTimestampUs } from '../src/viz/video-encode';

// ------------------------------------------------------------------ minimal readers

interface EbmlNode { id: number; start: number; dataStart: number; size: number; }

function readVint(b: Uint8Array, o: number, keepMarker: boolean): { value: number; len: number } {
  const first = b[o];
  let len = 1;
  while (len <= 8 && !(first & (0x80 >> (len - 1)))) len++;
  let value = keepMarker ? first : first & ((0x80 >> (len - 1)) - 1);
  for (let i = 1; i < len; i++) value = value * 256 + b[o + i];
  return { value, len };
}

function children(b: Uint8Array, start: number, end: number): EbmlNode[] {
  const out: EbmlNode[] = [];
  let o = start;
  while (o < end) {
    const id = readVint(b, o, true);
    const size = readVint(b, o + id.len, false);
    const dataStart = o + id.len + size.len;
    out.push({ id: id.value, start: o, dataStart, size: size.value });
    o = dataStart + size.value;
  }
  expect(o).toBe(end);
  return out;
}

const uint = (b: Uint8Array, n: EbmlNode) => {
  let v = 0;
  for (let i = 0; i < n.size; i++) v = v * 256 + b[n.dataStart + i];
  return v;
};
const find = (nodes: EbmlNode[], id: number) => nodes.find((n) => n.id === id)!;

interface Mp4Box { type: string; start: number; size: number; body: number; }
function boxes(b: Uint8Array, start: number, end: number): Mp4Box[] {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  const out: Mp4Box[] = [];
  let o = start;
  while (o < end) {
    const size = dv.getUint32(o);
    out.push({ type: String.fromCharCode(...b.subarray(o + 4, o + 8)), start: o, size, body: o + 8 });
    o += size;
  }
  expect(o).toBe(end);
  return out;
}
const box = (b: Uint8Array, path: string[], start = 0, end = b.length): Mp4Box => {
  const containerSkip: Record<string, number> = { stsd: 8 };
  let list = boxes(b, start, end);
  let cur: Mp4Box | undefined;
  for (const t of path) {
    cur = list.find((x) => x.type === t);
    if (!cur) throw new Error(`missing box ${t}`);
    const s = cur.body + (containerSkip[t] ?? 0);
    if (t !== path[path.length - 1]) list = boxes(b, s, cur.start + cur.size);
  }
  return cur!;
};

// ------------------------------------------------------------------ fixtures

const fakeFrame = (i: number, n = 50) => new Uint8Array(n + (i % 7)).map((_, k) => (i * 31 + k) & 255);

function muxWebM(count: number, fps: number, keyEvery: number) {
  const m = new WebMMuxer({ width: 64, height: 48, fps, codecId: 'V_VP9' });
  for (let i = 0; i < count; i++) m.addFrame(fakeFrame(i), frameTimestampUs(i, fps), i % keyEvery === 0);
  return joinParts(m.finalize());
}

describe('EBML vint', () => {
  it('encodes sizes with the length marker', () => {
    expect([...vint(0)]).toEqual([0x80]);
    expect([...vint(126)]).toEqual([0xfe]);
    expect([...vint(127)]).toEqual([0x40, 0x7f]); // 0x7f in 1 byte would be the reserved "unknown" value
    expect([...vint(5, 8)]).toEqual([1, 0, 0, 0, 0, 0, 0, 5]);
    expect(() => vint(200, 1)).toThrow();
  });
});

describe('WebM muxer', () => {
  const fps = 30, count = 95, keyEvery = 60;
  const file = muxWebM(count, fps, keyEvery);

  it('writes an EBML header and one Segment covering the rest of the file', () => {
    const top = children(file, 0, file.length);
    expect(top.map((n) => n.id)).toEqual([EBML_ID.EBML, EBML_ID.Segment]);
    const docType = find(children(file, top[0].dataStart, top[0].dataStart + top[0].size), EBML_ID.DocType);
    expect(new TextDecoder().decode(file.subarray(docType.dataStart, docType.dataStart + docType.size))).toBe('webm');
  });

  const seg = children(file, 0, file.length)[1];
  const segKids = children(file, seg.dataStart, seg.dataStart + seg.size);
  const clusters = segKids.filter((n) => n.id === EBML_ID.Cluster);

  it('has SeekHead, Info, Tracks, clusters, Cues in order with correct seek positions', () => {
    expect(segKids[0].id).toBe(EBML_ID.SeekHead);
    expect(segKids[1].id).toBe(EBML_ID.Info);
    expect(segKids[2].id).toBe(EBML_ID.Tracks);
    expect(segKids[segKids.length - 1].id).toBe(EBML_ID.Cues);
    const seeks = children(file, segKids[0].dataStart, segKids[0].dataStart + segKids[0].size);
    for (const s of seeks) {
      const kids = children(file, s.dataStart, s.dataStart + s.size);
      const idNode = find(kids, EBML_ID.SeekID);
      const target = readVint(file, idNode.dataStart, true).value;
      const pos = uint(file, find(kids, EBML_ID.SeekPosition));
      expect(readVint(file, seg.dataStart + pos, true).value).toBe(target);
    }
  });

  it('stores the duration, frame period and track info', () => {
    const info = children(file, segKids[1].dataStart, segKids[1].dataStart + segKids[1].size);
    expect(uint(file, find(info, EBML_ID.TimestampScale))).toBe(1_000_000);
    const d = find(info, EBML_ID.Duration);
    expect(new DataView(file.buffer, d.dataStart, 8).getFloat64(0)).toBeCloseTo((count / fps) * 1000, 6);
    const te = children(file, segKids[2].dataStart, segKids[2].dataStart + segKids[2].size)[0];
    const track = children(file, te.dataStart, te.dataStart + te.size);
    expect(uint(file, find(track, EBML_ID.DefaultDuration))).toBe(33_333_333);
    const codec = find(track, EBML_ID.CodecID);
    expect(new TextDecoder().decode(file.subarray(codec.dataStart, codec.dataStart + codec.size))).toBe('V_VP9');
  });

  it('starts a cluster at each key frame and stores every frame with exact ms timestamps', () => {
    expect(clusters.length).toBe(Math.ceil(count / keyEvery));
    const times: number[] = [];
    let frame = 0;
    for (const c of clusters) {
      const kids = children(file, c.dataStart, c.dataStart + c.size);
      expect(kids[0].id).toBe(EBML_ID.Timestamp);
      const base = uint(file, kids[0]);
      for (const blk of kids.slice(1)) {
        expect(blk.id).toBe(EBML_ID.SimpleBlock);
        const dv = new DataView(file.buffer, blk.dataStart, 4);
        expect(dv.getUint8(0)).toBe(0x81);
        times.push(base + dv.getInt16(1));
        expect((dv.getUint8(3) & 0x80) !== 0).toBe(frame % keyEvery === 0);
        expect([...file.subarray(blk.dataStart + 4, blk.dataStart + blk.size)]).toEqual([...fakeFrame(frame)]);
        frame++;
      }
    }
    expect(frame).toBe(count);
    expect(times).toEqual(Array.from({ length: count }, (_, i) => Math.round((i * 1000) / fps)));
  });

  it('writes one cue per cluster pointing at the cluster', () => {
    const cues = children(file, segKids[segKids.length - 1].dataStart, segKids[segKids.length - 1].dataStart + segKids[segKids.length - 1].size);
    expect(cues.length).toBe(clusters.length);
    cues.forEach((cp, k) => {
      const kids = children(file, cp.dataStart, cp.dataStart + cp.size);
      expect(uint(file, find(kids, EBML_ID.CueTime))).toBe(Math.round((k * keyEvery * 1000) / fps));
      const tp = find(kids, EBML_ID.CueTrackPositions);
      const pos = uint(file, find(children(file, tp.dataStart, tp.dataStart + tp.size), EBML_ID.CueClusterPosition));
      expect(seg.dataStart + pos).toBe(clusters[k].start);
    });
  });

  it('splits clusters before the int16 relative timestamp overflows', () => {
    const m = new WebMMuxer({ width: 16, height: 16, fps: 1, codecId: 'V_VP8' });
    for (let i = 0; i < 70; i++) m.addFrame(fakeFrame(i), i * 1e6, i === 0);
    const f = joinParts(m.finalize());
    const s = children(f, 0, f.length)[1];
    const cl = children(f, s.dataStart, s.dataStart + s.size).filter((n) => n.id === EBML_ID.Cluster);
    expect(cl.length).toBe(3);
  });

  it('rejects bad input', () => {
    const m = new WebMMuxer({ width: 16, height: 16, fps: 30, codecId: 'V_VP8' });
    expect(() => m.addFrame(fakeFrame(0), 0, false)).toThrow(/key frame/);
    m.addFrame(fakeFrame(0), 0, true);
    expect(() => m.addFrame(fakeFrame(1), 0, false)).toThrow(/non-increasing/);
    expect(() => new WebMMuxer({ width: 16, height: 16, fps: 30, codecId: 'V_VP8' }).finalize()).toThrow();
  });
});

describe('MP4 muxer', () => {
  const fps = 30, count = 75, keyEvery = 60;
  const avcC = new Uint8Array([1, 0x64, 0, 0x1f, 0xff, 0xe1, 0, 4, 0x67, 0x64, 0, 0x1f, 1, 0, 4, 0x68, 0xee, 0x3c, 0x80]);
  const m = new MP4Muxer({ width: 64, height: 48, fps });
  m.setDecoderConfig(avcC);
  for (let i = 0; i < count; i++) m.addFrame(fakeFrame(i), frameTimestampUs(i, fps), i % keyEvery === 0);
  const file = joinParts(m.finalize());
  const dv = new DataView(file.buffer);

  it('lays out ftyp, moov, mdat', () => {
    expect(boxes(file, 0, file.length).map((b) => b.type)).toEqual(['ftyp', 'moov', 'mdat']);
  });

  it('uses exact 90 kHz frame durations and the full duration', () => {
    const stts = box(file, ['moov', 'trak', 'mdia', 'minf', 'stbl', 'stts']);
    expect(dv.getUint32(stts.body + 4)).toBe(1);
    expect(dv.getUint32(stts.body + 8)).toBe(count);
    expect(dv.getUint32(stts.body + 12)).toBe(3000);
    const mdhd = box(file, ['moov', 'trak', 'mdia', 'mdhd']);
    expect(dv.getUint32(mdhd.body + 12)).toBe(90000);
    expect(dv.getUint32(mdhd.body + 16)).toBe(count * 3000);
    const mvhd = box(file, ['moov', 'mvhd']);
    expect(dv.getUint32(mvhd.body + 16)).toBe(count * 3000);
  });

  it('indexes sizes, key frames and the chunk offset', () => {
    const stbl = ['moov', 'trak', 'mdia', 'minf', 'stbl'];
    const stsz = box(file, [...stbl, 'stsz']);
    expect(dv.getUint32(stsz.body + 8)).toBe(count);
    const stss = box(file, [...stbl, 'stss']);
    expect(dv.getUint32(stss.body + 4)).toBe(2);
    expect([dv.getUint32(stss.body + 8), dv.getUint32(stss.body + 12)]).toEqual([1, keyEvery + 1]);
    const stco = box(file, [...stbl, 'stco']);
    let off = dv.getUint32(stco.body + 8);
    for (let i = 0; i < count; i++) {
      const size = dv.getUint32(stsz.body + 12 + 4 * i);
      expect([...file.subarray(off, off + size)]).toEqual([...fakeFrame(i)]);
      off += size;
    }
    expect(off).toBe(file.length);
    const avc = box(file, [...stbl, 'stsd', 'avc1']);
    const inner = boxes(file, avc.body + 78, avc.start + avc.size);
    expect(inner[0].type).toBe('avcC');
    expect([...file.subarray(inner[0].body, inner[0].start + inner[0].size)]).toEqual([...avcC]);
  });

  it('handles 24 fps exactly', () => {
    const m24 = new MP4Muxer({ width: 16, height: 16, fps: 24 });
    for (let i = 0; i < 10; i++) m24.addFrame(fakeFrame(i), frameTimestampUs(i, 24), i === 0);
    expect(m24.sampleTimes().durations).toEqual(new Array(10).fill(3750));
  });

  it('requires avcC', () => {
    const m2 = new MP4Muxer({ width: 16, height: 16, fps: 30 });
    m2.addFrame(fakeFrame(0), 0, true);
    expect(() => m2.finalize()).toThrow(/avcC/);
  });
});

// ------------------------------------------------------------------ ffprobe validation with real encoded frames

const hasFfmpeg = (() => {
  try {
    execFileSync('ffmpeg', ['-version'], { stdio: 'ignore' });
    execFileSync('ffprobe', ['-version'], { stdio: 'ignore' });
    return true;
  } catch { return false; }
})();

/** IVF (VP8/VP9 raw) -> frames */
function readIvf(b: Uint8Array): { data: Uint8Array; key: boolean }[] {
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength);
  let o = dv.getUint16(6, true);
  const out: { data: Uint8Array; key: boolean }[] = [];
  while (o + 12 <= b.length) {
    const size = dv.getUint32(o, true);
    out.push({ data: b.slice(o + 12, o + 12 + size), key: out.length === 0 });
    o += 12 + size;
  }
  return out;
}

/** Annex B H.264 -> access units in 'avc' (4-byte length) format + avcC */
function annexBToAvc(b: Uint8Array): { avcC: Uint8Array; frames: { data: Uint8Array; key: boolean }[] } {
  const nals: Uint8Array[] = [];
  let i = 0, start = -1;
  while (i + 3 <= b.length) {
    if (b[i] === 0 && b[i + 1] === 0 && (b[i + 2] === 1 || (b[i + 2] === 0 && b[i + 3] === 1))) {
      if (start >= 0) nals.push(b.subarray(start, i));
      i += b[i + 2] === 1 ? 3 : 4;
      start = i;
    } else i++;
  }
  if (start >= 0) nals.push(b.subarray(start));
  let sps: Uint8Array | null = null, pps: Uint8Array | null = null;
  const frames: { data: Uint8Array; key: boolean }[] = [];
  let cur: Uint8Array[] = [], key = false;
  const push = () => {
    if (!cur.length) return;
    frames.push({ data: joinParts(cur.flatMap((n) => { const l = new Uint8Array(4); new DataView(l.buffer).setUint32(0, n.length); return [l, n]; })), key });
    cur = []; key = false;
  };
  for (const n of nals) {
    const t = n[0] & 0x1f;
    if (t === 7) { sps = n; continue; }
    if (t === 8) { pps = n; continue; }
    if (t === 9 || t === 6) continue; // AUD / SEI
    if ((t === 1 || t === 5) && (n[1] & 0x80)) push(); // first_mb_in_slice == 0 starts a new picture
    if (t === 5) key = true;
    cur.push(n);
  }
  push();
  if (!sps || !pps) throw new Error('no SPS/PPS');
  const avcC = joinParts([new Uint8Array([1, sps[1], sps[2], sps[3], 0xff, 0xe1, sps.length >> 8, sps.length & 255]), sps,
    new Uint8Array([1, pps.length >> 8, pps.length & 255]), pps]);
  return { avcC, frames };
}

function ffprobeFrames(file: string): { pts: number[]; count: number; duration: number; codec: string; fps: string } {
  const out = JSON.parse(execFileSync('ffprobe', ['-v', 'error', '-select_streams', 'v:0', '-count_frames',
    '-show_entries', 'stream=codec_name,nb_read_frames,r_frame_rate:format=duration:frame=pts_time',
    '-of', 'json', file]).toString());
  return {
    pts: out.frames.map((f: { pts_time: string }) => parseFloat(f.pts_time)),
    count: parseInt(out.streams[0].nb_read_frames, 10),
    duration: parseFloat(out.format.duration),
    codec: out.streams[0].codec_name,
    fps: out.streams[0].r_frame_rate,
  };
}

describe.skipIf(!hasFfmpeg)('muxed files validate with ffprobe', () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'mux-'));
  const N = 90, fps = 30;
  const src = ['-f', 'lavfi', '-i', `testsrc2=size=160x96:rate=${fps}`, '-frames:v', String(N), '-pix_fmt', 'yuv420p'];
  const check = (file: string, codec: string) => {
    // decode every frame: errors make ffmpeg exit non-zero with -xerror
    execFileSync('ffmpeg', ['-v', 'error', '-xerror', '-i', file, '-f', 'null', '-']);
    const p = ffprobeFrames(file);
    expect(p.codec).toBe(codec);
    expect(p.count).toBe(N);
    expect(p.duration).toBeCloseTo(N / fps, 2);
    expect(p.fps).toBe('30/1');
    p.pts.forEach((t, i) => expect(t).toBeCloseTo(i / fps, 3));
  };

  for (const [name, enc, codecId] of [['vp9', 'libvpx-vp9', 'V_VP9'], ['vp8', 'libvpx', 'V_VP8']] as const) {
    it(`remuxes ${name} into a valid WebM`, () => {
      const ivf = path.join(dir, `${name}.ivf`);
      execFileSync('ffmpeg', ['-v', 'error', '-y', ...src, '-c:v', enc, '-g', '60', '-b:v', '300k', '-f', 'ivf', ivf]);
      const frames = readIvf(new Uint8Array(fs.readFileSync(ivf)));
      expect(frames.length).toBe(N);
      const m = new WebMMuxer({ width: 160, height: 96, fps, codecId });
      // key flags from the bitstream: VP8 frame tag bit 0 == 0, VP9 uncompressed header frame_type bit
      frames.forEach((f, i) => m.addFrame(f.data, frameTimestampUs(i, fps), name === 'vp8' ? (f.data[0] & 1) === 0 : (f.data[0] & 0x04) === 0));
      const out = path.join(dir, `${name}.webm`);
      fs.writeFileSync(out, joinParts(m.finalize()));
      check(out, name);
    });
  }

  it('remuxes H.264 into a valid MP4', () => {
    const h264 = path.join(dir, 'a.h264');
    execFileSync('ffmpeg', ['-v', 'error', '-y', ...src, '-c:v', 'libx264', '-bf', '0', '-g', '60', '-f', 'h264', h264]);
    const { avcC, frames } = annexBToAvc(new Uint8Array(fs.readFileSync(h264)));
    expect(frames.length).toBe(N);
    expect(frames[0].key && frames[60].key).toBe(true);
    const m = new MP4Muxer({ width: 160, height: 96, fps });
    m.setDecoderConfig(avcC);
    frames.forEach((f, i) => m.addFrame(f.data, frameTimestampUs(i, fps), f.key));
    const out = path.join(dir, 'a.mp4');
    fs.writeFileSync(out, joinParts(m.finalize()));
    check(out, 'h264');
  });
});
