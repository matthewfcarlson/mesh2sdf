#!/usr/bin/env node
// mq: send heavy mesh2sdf jobs to the shared remote-Mac job queue (hulk's tools/jobq.py). See scripts/queue/README.md.
//   mq run    [opts] -- CMD...   pack + submit + wait + fetch outputs to build/queue-out/ID/ + log tail
//   mq submit [opts] -- CMD...   pack + submit, print job id
//   mq wait ID...  | mq result ID | mq status [--all] | mq cancel ID... | mq cancel --all   (only name "mesh2sdf")
import { spawnSync } from 'node:child_process';
import * as fs from 'node:fs';
import * as os from 'node:os';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';
import { localOutPath, packRepo, splitNul, submitJob } from './lib.mjs';

const NAME = 'mesh2sdf';
const REPO = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const HULK = process.env.HULK_REPO || path.join(os.homedir(), 'git/hulk-ultimate-destruction-decomp');
const PY = path.join(HULK, 'build/venv/bin/python');
const JOBQ = path.join(HULK, 'tools/jobq.py');
const OUT_ROOT = path.join(REPO, 'build/queue-out');

function die(msg, code = 2) {
  console.error(`mq: ${msg}`);
  process.exit(code);
}

/** Runs jobq.py (read/submit/wait/result/status/cancel only) from the hulk checkout. Never anything else. */
function jobq(args, { inherit = false } = {}) {
  if (!fs.existsSync(PY) || !fs.existsSync(JOBQ)) die(`hulk queue not found (HULK_REPO=${HULK}): need build/venv/bin/python and tools/jobq.py`);
  if (!['submit', 'wait', 'result', 'status', 'cancel'].includes(args[0])) die(`refusing jobq subcommand ${args[0]}`);
  const r = spawnSync(PY, [JOBQ, ...args], { cwd: HULK, encoding: 'utf8', stdio: inherit ? ['ignore', 'inherit', 'inherit'] : 'pipe', maxBuffer: 64 << 20 });
  return { code: r.status ?? 1, stdout: r.stdout ?? '', stderr: r.stderr ?? '' };
}

function git(args) {
  const r = spawnSync('git', args, { cwd: REPO, encoding: 'buffer', maxBuffer: 256 << 20 });
  if (r.status !== 0) die(`git ${args.join(' ')} failed: ${r.stderr}`);
  return r.stdout;
}

function pack(include) {
  const io = {
    listFiles: () => splitNul(git(['ls-files', '-z', '--cached', '--others', '--exclude-standard']).toString('utf8')),
    lstat: (p) => {
      try {
        const s = fs.lstatSync(path.join(REPO, p));
        return { size: s.size, symlink: s.isSymbolicLink() };
      } catch {
        return null;
      }
    },
    read: (p) => fs.readFileSync(path.join(REPO, p)),
    isExec: (p) => (fs.statSync(path.join(REPO, p)).mode & 0o111) !== 0,
  };
  return packRepo(io, { include });
}

function parseOpts(argv) {
  const i = argv.indexOf('--');
  if (i < 0) die('missing `-- CMD...`');
  const flags = argv.slice(0, i);
  const o = { cmd: argv.slice(i + 1), name: NAME, needs: 'any', slots: 1, limit: 900, prio: -10, attempts: 2, outs: [], include: [], noDeps: false };
  for (let k = 0; k < flags.length; k++) {
    const f = flags[k];
    const val = () => flags[++k] ?? die(`${f} needs a value`);
    if (f === '--needs') o.needs = val();
    else if (f === '--slots') o.slots = Number(val());
    else if (f === '--limit') o.limit = Number(val());
    else if (f === '--prio') o.prio = Number(val());
    else if (f === '--attempts') o.attempts = Number(val());
    else if (f === '--host') o.host = val();
    else if (f === '--out') o.outs.push(val());
    else if (f === '--include') o.include.push(val());
    else if (f === '--no-deps') o.noDeps = true;
    else die(`unknown option ${f}`);
  }
  if (!o.cmd.length) die('empty command');
  if (!['any', 'gpu'].includes(o.needs)) die('--needs must be any or gpu');
  if (o.prio > -1) die('mesh2sdf jobs must run below hulk\'s default priority (0): use --prio <= -1');
  return o;
}

function submit(o) {
  const p = pack(o.include);
  console.error(`mq: packed ${p.files.length} files, ${(p.bytes / 1048576).toFixed(1)} MB (${(p.tgz.length / 1024).toFixed(0)} KB tgz, ${p.sha.slice(0, 12)}); skipped ${p.skipped.length}`);
  const id = submitJob({
    jobq,
    writeTarball: (buf, sha) => {
      const dir = path.join(OUT_ROOT, '.pack');
      fs.mkdirSync(dir, { recursive: true });
      const f = path.join(dir, `${sha.slice(0, 16)}.tgz`);
      if (!fs.existsSync(f)) fs.writeFileSync(f, buf);
      return f;
    },
  }, p, o);
  return id;
}

function info(id) {
  const r = jobq(['result', String(id), '--json']);
  try {
    return JSON.parse(r.stdout.trim().split('\n').pop());
  } catch {
    return null;
  }
}

function fetchOutputs(id) {
  const j = info(id);
  if (!j) return null;
  const dest = path.join(OUT_ROOT, String(id));
  fs.mkdirSync(dest, { recursive: true });
  const prefix = `build/jobs/out/${id}/`;
  for (const o of j.outputs ?? []) {
    const rel = o.startsWith(prefix) ? o.slice(prefix.length) : o;
    const target = o.endsWith('/log') && rel === 'log' ? 'job.log' : localOutPath(rel);
    const to = path.join(dest, target);
    fs.mkdirSync(path.dirname(to), { recursive: true });
    fs.copyFileSync(path.join(HULK, o), to);
  }
  return { j, dest };
}

function report(id) {
  const f = fetchOutputs(id);
  if (!f) die(`cannot read job ${id}`, 3);
  const { j, dest } = f;
  const wait = j.started && j.submitted ? (j.started - j.submitted).toFixed(0) : '?';
  const logp = path.join(dest, 'job.log');
  if (fs.existsSync(logp)) {
    const lines = fs.readFileSync(logp, 'utf8').split('\n');
    console.log(`--- log tail (${logp}) ---\n${lines.slice(-40).join('\n')}`);
  }
  console.log(`job ${id}: ${j.state} exit=${j.exit_code} host=${j.host} queue-wait=${wait}s run-wall=${j.wall}s attempts=${j.attempts}${j.reason ? ` reason=${j.reason}` : ''}`);
  console.log(`outputs: ${dest}`);
  return j.state === 'done' ? 0 : (j.exit_code || 1);
}

function ownJob(id) {
  const j = info(id);
  if (!j) die(`job ${id} not found`, 3);
  if (j.name !== NAME) die(`job ${id} belongs to "${j.name}", not ${NAME}: refusing`);
}

const [cmd, ...rest] = process.argv.slice(2);
switch (cmd) {
  case 'submit': {
    console.log(submit(parseOpts(rest)));
    break;
  }
  case 'run': {
    const o = parseOpts(rest);
    const id = submit(o);
    console.error(`mq: job ${id} queued (needs=${o.needs} slots=${o.slots} prio=${o.prio} limit=${o.limit}s); waiting`);
    const w = jobq(['wait', String(id)], { inherit: true });
    const code = report(id);
    process.exit(w.code === 2 ? 2 : code);
    break;
  }
  case 'wait':
    process.exit(jobq(['wait', ...rest], { inherit: true }).code);
    break;
  case 'result': {
    if (!rest[0]) die('usage: mq result ID');
    process.exit(report(Number(rest[0])));
    break;
  }
  case 'status':
    process.exit(jobq(['status', ...(rest.includes('--all') ? ['--all'] : ['--name', NAME])], { inherit: true }).code);
    break;
  case 'cancel': {
    if (rest[0] === '--all') process.exit(jobq(['cancel', '--name', NAME, '--all'], { inherit: true }).code);
    if (!rest.length) die('usage: mq cancel ID... | mq cancel --all (cancels only name "mesh2sdf")');
    for (const id of rest) ownJob(Number(id));
    process.exit(jobq(['cancel', ...rest], { inherit: true }).code);
    break;
  }
  default:
    console.error('usage: mq run|submit [--needs any|gpu] [--slots N] [--limit S] [--prio -N] [--attempts N] [--host H] [--out PATH]... [--include BIGFILE]... [--no-deps] -- CMD...\n       mq wait ID... | result ID | status [--all] | cancel ID... | cancel --all');
    process.exit(2);
}
