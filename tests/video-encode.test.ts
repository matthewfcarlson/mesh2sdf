import { describe, expect, it } from 'vitest';
import {
  avcCodecString, createMuxer, frameTimestampUs, keyFrameInterval, pickVideoCodec, runEncodeLoop, videoBitrate,
  videoCodecCandidates, vp9CodecString,
} from '../src/viz/video-encode';
import { MP4Muxer, WebMMuxer } from '../src/viz/video-mux';

describe('video encode config', () => {
  it('scales bitrate with resolution and fps within limits', () => {
    expect(videoBitrate(1280, 720, 30)).toBe(Math.round(1280 * 720 * 30 * 0.2));
    expect(videoBitrate(1920, 1080, 60)).toBeGreaterThan(videoBitrate(1280, 720, 30));
    expect(videoBitrate(16, 16, 24)).toBe(1e6);
    expect(videoBitrate(8192, 8192, 60)).toBe(60e6);
  });

  it('places key frames every ~2 s and exact timestamps', () => {
    expect(keyFrameInterval(30)).toBe(60);
    expect(keyFrameInterval(24)).toBe(48);
    expect(keyFrameInterval(0.1)).toBe(1);
    expect(frameTimestampUs(3, 30)).toBe(100000);
    expect(frameTimestampUs(1, 30)).toBe(33333);
    expect(frameTimestampUs(2, 30)).toBe(66667);
  });

  it('picks codec levels that fit the resolution', () => {
    expect(avcCodecString(1280, 720, 30)).toBe('avc1.64001f');
    expect(avcCodecString(1920, 1080, 30)).toBe('avc1.640028');
    expect(avcCodecString(1920, 1080, 60)).toBe('avc1.64002a');
    expect(avcCodecString(640, 360, 60)).toBe('avc1.64001f');
    expect(vp9CodecString(1280, 720, 30)).toBe('vp09.00.31.08');
    expect(vp9CodecString(1920, 1080, 60)).toBe('vp09.00.41.08');
  });

  it('probes candidates in order and honours a preferred container', async () => {
    const seen: string[] = [];
    const only = (ok: string) => async (c: VideoEncoderConfig) => { seen.push(c.codec); return { supported: c.codec.startsWith(ok) }; };
    expect((await pickVideoCodec(1280, 720, 30, { probe: only('avc1') }))?.container).toBe('mp4');
    const vp9 = await pickVideoCodec(1280, 720, 30, { probe: only('vp09') });
    expect(vp9?.label).toBe('VP9 (WebM)');
    expect(vp9?.config).toMatchObject({ width: 1280, height: 720, framerate: 30, bitrate: videoBitrate(1280, 720, 30) });
    seen.length = 0;
    expect((await pickVideoCodec(1280, 720, 30, { probe: only('vp8'), prefer: 'webm' }))?.codec).toBe('vp8');
    expect(seen).toEqual(['vp09.00.31.08', 'vp8']);
    const throwing = async () => { throw new TypeError('bad'); };
    expect(await pickVideoCodec(1280, 720, 30, { probe: throwing })).toBeNull();
    expect(await pickVideoCodec(1280, 720, 30)).toBeNull(); // no VideoEncoder in Node
  });

  it('asks for avc-format H.264 and makes the matching muxer', () => {
    const [avc, vp9, vp8] = videoCodecCandidates(640, 360, 30);
    expect(avc.config.avc).toEqual({ format: 'avc' });
    expect(createMuxer(avc, 640, 360, 30)).toBeInstanceOf(MP4Muxer);
    expect(createMuxer(vp9, 640, 360, 30)).toBeInstanceOf(WebMMuxer);
    expect(createMuxer(vp8, 640, 360, 30).mimeType).toBe('video/webm');
  });
});

/** Fake encoder whose queue drains one frame per `waitDequeue` tick. */
function fakeEncoder(drainPerTick = 1) {
  let queue = 0;
  const log: string[] = [];
  const submitted: { i: number; ts: number; dur: number; key: boolean }[] = [];
  return {
    log, submitted,
    queueSize: () => queue,
    submit: (i: number, ts: number, dur: number, key: boolean) => { queue++; submitted.push({ i, ts, dur, key }); log.push(`submit ${i}`); },
    waitDequeue: async () => { await Promise.resolve(); queue = Math.max(0, queue - drainPerTick); log.push('dequeue'); },
    render: (i: number) => { log.push(`render ${i} q=${queue}`); },
  };
}

describe('runEncodeLoop pacing', () => {
  it('submits every frame once with exact timestamps, durations and key frames', async () => {
    const enc = fakeEncoder();
    const progress: number[] = [];
    await runEncodeLoop({ frames: 125, fps: 30, keyInterval: 60, ...enc, onProgress: (d) => progress.push(d) });
    expect(enc.submitted.map((s) => s.i)).toEqual(Array.from({ length: 125 }, (_, i) => i));
    enc.submitted.forEach((s, i) => {
      expect(s.ts).toBe(Math.round((i * 1e6) / 30));
      expect(s.ts + s.dur).toBe(Math.round(((i + 1) * 1e6) / 30));
      expect(s.key).toBe(i % 60 === 0);
    });
    expect(progress).toEqual(Array.from({ length: 125 }, (_, i) => i + 1));
  });

  it('renders frame i only after the encoder took frame i-1 (default maxQueue 0)', async () => {
    const enc = fakeEncoder();
    await runEncodeLoop({ frames: 5, fps: 30, keyInterval: 60, ...enc });
    for (const line of enc.log.filter((l) => l.startsWith('render'))) expect(line.endsWith('q=0')).toBe(true);
    expect(enc.log.slice(0, 4)).toEqual(['render 0 q=0', 'submit 0', 'dequeue', 'render 1 q=0']);
  });

  it('allows a deeper queue when asked', async () => {
    const enc = fakeEncoder();
    await runEncodeLoop({ frames: 6, fps: 30, keyInterval: 60, maxQueue: 2, ...enc });
    expect(enc.log.slice(0, 5)).toEqual(['render 0 q=0', 'submit 0', 'render 1 q=1', 'submit 1', 'render 2 q=2']);
    expect(Math.max(...enc.log.filter((l) => l.startsWith('render')).map((l) => +l.split('q=')[1]))).toBe(2);
  });

  it('waits for a slow encoder instead of dropping frames', async () => {
    let queue = 0, ticks = 0;
    const out: number[] = [];
    await runEncodeLoop({
      frames: 10, fps: 24, keyInterval: 48,
      render: () => {}, submit: (i) => { queue++; out.push(i); },
      queueSize: () => queue,
      waitDequeue: async () => { await new Promise((r) => setTimeout(r, 0)); if (++ticks % 3 === 0) queue--; },
    });
    expect(out).toEqual([0, 1, 2, 3, 4, 5, 6, 7, 8, 9]);
    expect(ticks).toBe(30);
  });

  it('stops on abort, including while waiting on the queue', async () => {
    const ctl = new AbortController();
    const enc = fakeEncoder(0); // never drains
    let waits = 0;
    const p = runEncodeLoop({ frames: 10, fps: 30, keyInterval: 60, ...enc, signal: ctl.signal,
      waitDequeue: async () => { await new Promise((r) => setTimeout(r, 0)); if (++waits === 3) ctl.abort(); } });
    await expect(p).rejects.toMatchObject({ name: 'AbortError' });
    expect(enc.submitted.length).toBe(1);
    const pre = new AbortController();
    pre.abort();
    const enc2 = fakeEncoder();
    await expect(runEncodeLoop({ frames: 3, fps: 30, keyInterval: 60, ...enc2, signal: pre.signal })).rejects.toMatchObject({ name: 'AbortError' });
    expect(enc2.submitted.length).toBe(0);
  });

  it('surfaces encoder errors via check()', async () => {
    const enc = fakeEncoder();
    let err: Error | null = null;
    const p = runEncodeLoop({ frames: 10, fps: 30, keyInterval: 60, ...enc,
      submit: (i, ...rest) => { enc.submit(i, ...rest); if (i === 2) err = new Error('encode failed'); },
      check: () => { if (err) throw err; } });
    await expect(p).rejects.toThrow('encode failed');
    expect(enc.submitted.length).toBe(3);
  });
});
