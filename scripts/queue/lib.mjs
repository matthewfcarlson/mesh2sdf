// Pure helpers for the mesh2sdf job-queue wrapper (mq.mjs). No network, no queue access: everything that touches
// the outside world goes through an injected runner so tests can fake it.
import { createHash } from 'node:crypto';
import { gzipSync } from 'node:zlib';

/** Directory prefixes / names never shipped to a host. */
export const DENY_PREFIXES = ['.git/', 'node_modules/', 'dist/', '.claude/', 'build/', 'screenshots/', 'coverage/', '.cache/'];
export const DENY_EXACT = ['.DS_Store'];
/** Files above this size are refused (not shipped) unless named with --include. */
export const DEFAULT_MAX_FILE_BYTES = 3 * 1024 * 1024;
/** Total tarball uncompressed budget. */
export const DEFAULT_MAX_TOTAL_BYTES = 40 * 1024 * 1024;
export const TARBALL_NAME = 'm2s-src.tgz';
export const REMOTE_DIR = 'm2s';

/**
 * Decide which files to ship. entries: [{path, size, symlink?}] (already limited to tracked + untracked-not-ignored).
 * Returns {files: string[] (sorted), skipped: [{path, reason}], refused: [{path, size}]}.
 */
export function selectFiles(entries, opts = {}) {
  const maxFile = opts.maxFileBytes ?? DEFAULT_MAX_FILE_BYTES;
  const include = new Set(opts.include ?? []);
  const files = [];
  const skipped = [];
  const refused = [];
  for (const e of entries) {
    const p = e.path;
    const named = include.has(p);
    if (e.symlink) {
      skipped.push({ path: p, reason: 'symlink' });
    } else if (p.startsWith('/') || p.split('/').includes('..')) {
      skipped.push({ path: p, reason: 'unsafe-path' });
    } else if (!named && (DENY_EXACT.includes(p.split('/').pop()) || DENY_PREFIXES.some((d) => p.startsWith(d) || p.includes('/' + d)))) {
      skipped.push({ path: p, reason: 'denied' });
    } else if (!named && e.size > maxFile) {
      refused.push({ path: p, size: e.size });
    } else {
      files.push(p);
    }
  }
  files.sort();
  return { files, skipped, refused };
}

function octal(n, len) {
  return n.toString(8).padStart(len - 1, '0') + '\0';
}

function splitUstarPath(p) {
  if (Buffer.byteLength(p) <= 100) return { name: p, prefix: '' };
  const parts = p.split('/');
  for (let i = 1; i < parts.length; i++) {
    const prefix = parts.slice(0, i).join('/');
    const name = parts.slice(i).join('/');
    if (Buffer.byteLength(prefix) <= 155 && Buffer.byteLength(name) <= 100) return { name, prefix };
  }
  throw new Error(`path too long for ustar: ${p}`);
}

/** Deterministic ustar archive: sorted order, mtime 0, uid/gid 0, mode 0644/0755. files: [{path, data: Buffer, exec?}] */
export function makeTar(files) {
  const chunks = [];
  for (const f of [...files].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))) {
    const { name, prefix } = splitUstarPath(f.path);
    const h = Buffer.alloc(512, 0);
    h.write(name, 0, 100);
    h.write(octal(f.exec ? 0o755 : 0o644, 8), 100);
    h.write(octal(0, 8), 108);
    h.write(octal(0, 8), 116);
    h.write(octal(f.data.length, 12), 124);
    h.write(octal(0, 12), 136);
    h.write('        ', 148); // checksum placeholder (8 spaces)
    h.write('0', 156);
    h.write('ustar\0', 257);
    h.write('00', 263);
    h.write(prefix, 345, 155);
    let sum = 0;
    for (const b of h) sum += b;
    h.write(sum.toString(8).padStart(6, '0') + '\0 ', 148);
    chunks.push(h, f.data);
    const pad = (512 - (f.data.length % 512)) % 512;
    if (pad) chunks.push(Buffer.alloc(pad, 0));
  }
  chunks.push(Buffer.alloc(1024, 0));
  return Buffer.concat(chunks);
}

/** Deterministic .tgz (gzip header mtime is 0 in Node's zlib). */
export function makeTgz(files) {
  return gzipSync(makeTar(files), { level: 9 });
}

export function sha256(buf) {
  return createHash('sha256').update(buf).digest('hex');
}

/** Cache key for a host's node_modules: sha256 of package-lock.json (must match remote.sh, which uses shasum -a 256). */
export function cacheKey(lockContent) {
  return sha256(typeof lockContent === 'string' ? Buffer.from(lockContent) : lockContent);
}

/** Argv (after jobq's `--`) of the queued job: unpack the shipped tarball into ./m2s and hand over to remote.sh. */
export function buildJobArgv(cmd, opts = {}) {
  if (!cmd.length) throw new Error('empty command');
  const script = `set -e; mkdir -p ${REMOTE_DIR}; tar -xzf ${TARBALL_NAME} -C ${REMOTE_DIR}; cd ${REMOTE_DIR}; exec sh scripts/queue/remote.sh "$@"`;
  const pre = [];
  if (opts.noDeps) pre.push('--no-deps');
  return ['sh', '-c', script, 'm2s-job', ...pre, '--', ...cmd];
}

/** Args for `jobq.py submit` (no shell involved: callers spawn with an argv array, so no quoting issues). */
export function buildSubmitArgs(o) {
  const a = ['submit', '--name', o.name ?? 'mesh2sdf', '--needs', o.needs ?? 'any', '--slots', String(o.slots ?? 1),
    '--limit', String(o.limit ?? 900), '--prio', String(o.prio ?? -10), '--attempts', String(o.attempts ?? 2)];
  if (o.host) a.push('--host', o.host);
  a.push('--files', `${o.tarPath}=${TARBALL_NAME}`);
  const outs = (o.outs ?? []).map(remoteOutPath);
  if (outs.length) a.push('--out', ...outs);
  a.push('--', ...o.argv);
  return a;
}

/** A repo-relative --out path as seen from the job workspace. Rejects escapes. */
export function remoteOutPath(p) {
  const norm = p.replace(/^\.\//, '');
  if (norm.startsWith('/') || norm.split('/').includes('..')) throw new Error(`--out must be a relative path inside the repo: ${p}`);
  return `${REMOTE_DIR}/${norm}`;
}

/** Local relative path of a fetched file: strip the m2s/ prefix. */
export function localOutPath(p) {
  return p.startsWith(REMOTE_DIR + '/') ? p.slice(REMOTE_DIR.length + 1) : p;
}

/** Parse `git ls-files -z` style output. */
export function splitNul(s) {
  return s.split('\0').filter(Boolean);
}

/**
 * Submit a packed snapshot. deps = { jobq(args): {code, stdout, stderr}, writeTarball(buf, sha): absolute path }.
 * o = {cmd, name, needs, slots, limit, prio, attempts, host, outs, noDeps}. Returns the job id (number).
 */
export function submitJob(deps, pack, o) {
  const tarPath = deps.writeTarball(pack.tgz, pack.sha);
  const args = buildSubmitArgs({ ...o, tarPath, argv: buildJobArgv(o.cmd, { noDeps: o.noDeps }) });
  const r = deps.jobq(args);
  if (r.code !== 0) throw new Error(`jobq submit failed (exit ${r.code}): ${(r.stderr || r.stdout).trim().slice(-400)}`);
  const m = r.stdout.trim().split('\n').pop().trim();
  if (!/^\d+$/.test(m)) throw new Error(`unexpected jobq submit output: ${r.stdout.trim().slice(-200)}`);
  return Number(m);
}

/**
 * Collect the shippable snapshot of a working tree: tracked files at their current (possibly modified) content plus
 * untracked non-ignored files, i.e. `git archive HEAD` + uncommitted changes, honouring .gitignore.
 * io = { listFiles(): string[] (git ls-files -z --cached --others --exclude-standard), lstat(path): {size, symlink} | null,
 *        read(path): Buffer, isExec(path): boolean }
 * Returns {tgz, sha, files, skipped, refused, bytes}. Throws when files are refused (name them with include).
 */
export function packRepo(io, opts = {}) {
  const seen = new Set();
  const entries = [];
  for (const p of io.listFiles()) {
    if (seen.has(p)) continue;
    seen.add(p);
    const st = io.lstat(p);
    if (!st) continue; // deleted in the working tree
    entries.push({ path: p, size: st.size, symlink: st.symlink });
  }
  const sel = selectFiles(entries, opts);
  if (sel.refused.length) {
    const list = sel.refused.map((r) => `${r.path} (${(r.size / 1048576).toFixed(1)} MB)`).join(', ');
    throw new Error(`refusing to ship large files (name them with --include PATH to allow): ${list}`);
  }
  let bytes = 0;
  const files = sel.files.map((p) => {
    const data = io.read(p);
    bytes += data.length;
    return { path: p, data, exec: io.isExec(p) };
  });
  const max = opts.maxTotalBytes ?? DEFAULT_MAX_TOTAL_BYTES;
  if (bytes > max) throw new Error(`snapshot is ${(bytes / 1048576).toFixed(1)} MB uncompressed, over the ${max / 1048576} MB budget`);
  const tgz = makeTgz(files);
  return { tgz, sha: sha256(tgz), files: sel.files, skipped: sel.skipped, refused: sel.refused, bytes };
}
