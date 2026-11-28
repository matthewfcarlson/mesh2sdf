import { describe, expect, it } from 'vitest';
import { execFileSync } from 'child_process';
import * as fs from 'fs';
import * as os from 'os';
import * as path from 'path';
import { createZip, crc32 } from '../src/viz/recorder';

const enc = new TextEncoder();

describe('store-only zip writer', () => {
  it('computes the standard CRC-32', () => {
    expect(crc32(enc.encode('123456789'))).toBe(0xcbf43926);
    expect(crc32(new Uint8Array(0))).toBe(0);
  });

  it('writes parseable local headers, central directory and end record', () => {
    const files = [
      { name: 'frame-000.png', data: enc.encode('hello') },
      { name: 'frame-001.png', data: new Uint8Array(1000).map((_, i) => i & 255) },
    ];
    const zip = createZip(files);
    const dv = new DataView(zip.buffer, zip.byteOffset, zip.byteLength);
    // walk local headers
    let o = 0;
    for (const f of files) {
      expect(dv.getUint32(o, true)).toBe(0x04034b50);
      expect(dv.getUint16(o + 8, true)).toBe(0);
      expect(dv.getUint32(o + 14, true)).toBe(crc32(f.data));
      const size = dv.getUint32(o + 18, true), nameLen = dv.getUint16(o + 26, true);
      expect(size).toBe(f.data.length);
      expect(new TextDecoder().decode(zip.subarray(o + 30, o + 30 + nameLen))).toBe(f.name);
      expect(Array.from(zip.subarray(o + 30 + nameLen, o + 30 + nameLen + size))).toEqual(Array.from(f.data));
      o += 30 + nameLen + size;
    }
    const end = zip.length - 22;
    expect(dv.getUint32(end, true)).toBe(0x06054b50);
    expect(dv.getUint16(end + 10, true)).toBe(2);
    expect(dv.getUint32(end + 16, true)).toBe(o); // central directory offset
    const cd = dv.getUint32(end + 12, true);
    expect(o + cd).toBe(end);
    expect(dv.getUint32(o, true)).toBe(0x02014b50);
    expect(dv.getUint32(o + 42, true)).toBe(0);
  });

  it('is accepted by unzip when available', () => {
    let hasUnzip = true;
    try { execFileSync('unzip', ['-v'], { stdio: 'ignore' }); } catch { hasUnzip = false; }
    if (!hasUnzip) return;
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'zip-test-'));
    const file = path.join(dir, 't.zip');
    fs.writeFileSync(file, createZip([{ name: 'a.txt', data: enc.encode('abc') }, { name: 'b/c.bin', data: new Uint8Array([1, 2, 3]) }]));
    const out = execFileSync('unzip', ['-t', file]).toString();
    expect(out).toMatch(/No errors detected/);
    fs.rmSync(dir, { recursive: true, force: true });
  });
});
