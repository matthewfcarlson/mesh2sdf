import { gunzipSync } from 'node:zlib';
import { describe, expect, it } from 'vitest';
import {
  buildJobArgv,
  buildSubmitArgs,
  cacheKey,
  localOutPath,
  makeTar,
  makeTgz,
  packRepo,
  remoteOutPath,
  selectFiles,
  sha256,
  splitNul,
  submitJob,
  TARBALL_NAME,
  type PackIO,
} from '../scripts/queue/lib.mjs';

const e = (path: string, size = 10, symlink = false) => ({ path, size, symlink });

function readTar(buf: Buffer): { name: string; data: string; mode: number; mtime: number }[] {
  const out: { name: string; data: string; mode: number; mtime: number }[] = [];
  let off = 0;
  while (off + 512 <= buf.length && buf[off] !== 0) {
    const h = buf.subarray(off, off + 512);
    const str = (a: number, b: number) => h.subarray(a, b).toString().replace(/\0.*$/, '');
    const size = parseInt(str(124, 136), 8);
    const prefix = str(345, 500);
    out.push({
      name: (prefix ? prefix + '/' : '') + str(0, 100),
      mode: parseInt(str(100, 108), 8),
      mtime: parseInt(str(136, 148), 8),
      data: buf.subarray(off + 512, off + 512 + size).toString(),
    });
    off += 512 + Math.ceil(size / 512) * 512;
  }
  return out;
}

describe('selectFiles', () => {
  it('skips denied dirs, symlinks and unsafe paths; sorts', () => {
    const r = selectFiles([
      e('src/b.ts'), e('src/a.ts'), e('node_modules/x/index.js'), e('dist/app.js'), e('.claude/worktrees/w/f'),
      e('build/queue-out/1/log'), e('docs/node_modules/y.js'), e('node_modules', 5, true), e('../evil'), e('.DS_Store'), e('public/.DS_Store'),
    ]);
    expect(r.files).toEqual(['src/a.ts', 'src/b.ts']);
    expect(r.skipped.map((s) => s.path)).toContain('node_modules');
    expect(r.skipped.find((s) => s.path === '../evil')?.reason).toBe('unsafe-path');
  });

  it('refuses large files unless named', () => {
    const big = e('public/meshes/big.obj', 5 * 1048576);
    expect(selectFiles([big]).refused).toEqual([{ path: 'public/meshes/big.obj', size: 5 * 1048576 }]);
    expect(selectFiles([big], { include: ['public/meshes/big.obj'] }).files).toEqual(['public/meshes/big.obj']);
    expect(selectFiles([e('a', 100)], { maxFileBytes: 50 }).refused).toHaveLength(1);
  });
});

describe('tarball', () => {
  const files = [
    { path: 'z.txt', data: Buffer.from('zz') },
    { path: 'a/b.sh', data: Buffer.from('#!/bin/sh\n'), exec: true },
    { path: 'deep/' + 'd'.repeat(90) + '/' + 'f'.repeat(90) + '.ts', data: Buffer.alloc(600, 7) },
  ];

  it('is deterministic regardless of input order', () => {
    const a = makeTgz(files);
    const b = makeTgz([...files].reverse());
    expect(a.equals(b)).toBe(true);
    expect(sha256(a)).toBe(sha256(b));
  });

  it('round-trips names, content, modes, zero mtime (ustar prefix for long paths)', () => {
    const entries = readTar(gunzipSync(makeTgz(files)));
    expect(entries.map((x) => x.name)).toEqual(files.map((f) => f.path).sort());
    const sh = entries.find((x) => x.name === 'a/b.sh')!;
    expect(sh.mode).toBe(0o755);
    expect(sh.data).toBe('#!/bin/sh\n');
    expect(entries.every((x) => x.mtime === 0)).toBe(true);
    expect(entries.find((x) => x.name === 'z.txt')!.mode).toBe(0o644);
    expect(entries.find((x) => x.name.endsWith('.ts'))!.data.length).toBe(600);
  });

  it('has a valid header checksum and 1024-byte end marker', () => {
    const tar = makeTar([{ path: 'x', data: Buffer.from('hi') }]);
    expect(tar.length).toBe(512 + 512 + 1024);
    const h = Buffer.from(tar.subarray(0, 512));
    const stored = parseInt(h.subarray(148, 154).toString(), 8);
    h.fill(0x20, 148, 156);
    expect(h.reduce((s, b) => s + b, 0)).toBe(stored);
  });

  it('rejects unrepresentable paths', () => {
    expect(() => makeTar([{ path: 'x'.repeat(300), data: Buffer.alloc(0) }])).toThrow(/too long/);
  });
});

describe('packRepo', () => {
  const mk = (list: string[], sizes: Record<string, number> = {}, gone: string[] = []): PackIO => ({
    listFiles: () => list,
    lstat: (p) => (gone.includes(p) ? null : { size: sizes[p] ?? 4, symlink: p === 'link' }),
    read: (p) => Buffer.from(`c:${p}`),
    isExec: (p) => p.endsWith('.sh'),
  });

  it('packs tracked+untracked, dedupes, drops deleted/denied, deterministic', () => {
    const io = mk(['b.ts', 'a.ts', 'a.ts', 'run.sh', 'gone.ts', 'node_modules/p/i.js', 'link'], {}, ['gone.ts']);
    const r = packRepo(io);
    expect(r.files).toEqual(['a.ts', 'b.ts', 'run.sh']);
    expect(packRepo(mk(['run.sh', 'a.ts', 'b.ts'])).sha).toBe(r.sha);
    expect(readTar(gunzipSync(r.tgz)).find((x) => x.name === 'run.sh')!.mode).toBe(0o755);
  });

  it('throws on oversize files and on exceeding the total budget', () => {
    expect(() => packRepo(mk(['big.bin'], { 'big.bin': 9e6 }))).toThrow(/large files.*big\.bin/);
    expect(packRepo(mk(['big.bin'], { 'big.bin': 9e6 }), { include: ['big.bin'] }).files).toEqual(['big.bin']);
    expect(() => packRepo(mk(['a'], {}), { maxTotalBytes: 1 })).toThrow(/budget/);
  });
});

describe('cacheKey', () => {
  it('is sha256 hex of the lockfile bytes (matches `shasum -a 256`)', () => {
    expect(cacheKey('')).toBe('e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855');
    expect(cacheKey('{"a":1}')).toBe(cacheKey(Buffer.from('{"a":1}')));
    expect(cacheKey('{"a":1}')).not.toBe(cacheKey('{"a":2}'));
    expect(cacheKey('x')).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe('command construction', () => {
  it('passes the user command as separate argv entries (no shell word splitting)', () => {
    const argv = buildJobArgv(['npx', 'vite-node', 'scripts/a b.ts', '--x=$HOME', "it's"]);
    expect(argv.slice(0, 2)).toEqual(['sh', '-c']);
    expect(argv[2]).toContain(`tar -xzf ${TARBALL_NAME} -C m2s`);
    expect(argv[2]).toContain('remote.sh "$@"');
    expect(argv[2]).not.toContain('vite-node'); // user args never interpolated into the script
    expect(argv.slice(3)).toEqual(['m2s-job', '--', 'npx', 'vite-node', 'scripts/a b.ts', '--x=$HOME', "it's"]);
    expect(buildJobArgv(['true'], { noDeps: true }).slice(3)).toEqual(['m2s-job', '--no-deps', '--', 'true']);
    expect(() => buildJobArgv([])).toThrow();
  });

  it('builds submit args: name, low prio, one tarball via SRC=DEST, outs under m2s/', () => {
    const a = buildSubmitArgs({ tarPath: '/t/x.tgz', needs: 'gpu', slots: 2, limit: 300, outs: ['out/r.json', './b/'], argv: ['sh', '-c', 's'] });
    expect(a.slice(0, 3)).toEqual(['submit', '--name', 'mesh2sdf']);
    expect(a[a.indexOf('--prio') + 1]).toBe('-10');
    expect(a[a.indexOf('--needs') + 1]).toBe('gpu');
    expect(a[a.indexOf('--files') + 1]).toBe(`/t/x.tgz=${TARBALL_NAME}`);
    const oi = a.indexOf('--out');
    expect(a.slice(oi + 1, oi + 3)).toEqual(['m2s/out/r.json', 'm2s/b/']);
    expect(a.slice(a.indexOf('--') + 1)).toEqual(['sh', '-c', 's']);
    // exactly one path after --files (a space-separated list would break remotely)
    expect(a[a.indexOf('--files') + 2]).toMatch(/^--/);
  });

  it('maps out paths and rejects escapes', () => {
    expect(remoteOutPath('a/b')).toBe('m2s/a/b');
    expect(() => remoteOutPath('../x')).toThrow();
    expect(() => remoteOutPath('/etc/passwd')).toThrow();
    expect(localOutPath('m2s/a/b')).toBe('a/b');
    expect(localOutPath('log')).toBe('log');
  });

  it('splits NUL lists', () => {
    expect(splitNul('a\0b c\0\0')).toEqual(['a', 'b c']);
  });
});

describe('submitJob with a fake jobq runner', () => {
  const pack = { tgz: Buffer.from('tgz'), sha: 'abcdef0123456789abcdef' };
  it('writes the tarball, calls jobq once, parses the id', () => {
    const calls: string[][] = [];
    const written: string[] = [];
    const id = submitJob(
      { jobq: (a) => { calls.push(a); return { code: 0, stdout: 'note\n4242\n', stderr: '' }; }, writeTarball: (_b, sha) => { written.push(sha); return `/tmp/${sha}.tgz`; } },
      pack,
      { cmd: ['echo', 'hi there'], needs: 'any' },
    );
    expect(id).toBe(4242);
    expect(written).toEqual([pack.sha]);
    expect(calls).toHaveLength(1);
    expect(calls[0][0]).toBe('submit');
    expect(calls[0]).toContain('/tmp/abcdef0123456789abcdef.tgz=m2s-src.tgz');
    expect(calls[0].slice(-2)).toEqual(['echo', 'hi there']);
  });

  it('surfaces failures', () => {
    const deps = (code: number, stdout: string) => ({ jobq: () => ({ code, stdout, stderr: 'boom' }), writeTarball: () => '/x' });
    expect(() => submitJob(deps(1, ''), pack, { cmd: ['x'] })).toThrow(/exit 1.*boom/);
    expect(() => submitJob(deps(0, 'garbage'), pack, { cmd: ['x'] })).toThrow(/unexpected/);
  });
});
