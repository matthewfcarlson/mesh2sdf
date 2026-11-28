export interface Entry { path: string; size: number; symlink?: boolean }
export interface SelectOpts { maxFileBytes?: number; include?: string[] }
export interface Selection {
  files: string[];
  skipped: { path: string; reason: string }[];
  refused: { path: string; size: number }[];
}
export interface SubmitOpts {
  name?: string; needs?: string; slots?: number; limit?: number; prio?: number; attempts?: number;
  host?: string; tarPath: string; outs?: string[]; argv: string[];
}
export const DENY_PREFIXES: string[];
export const DENY_EXACT: string[];
export const DEFAULT_MAX_FILE_BYTES: number;
export const DEFAULT_MAX_TOTAL_BYTES: number;
export const TARBALL_NAME: string;
export const REMOTE_DIR: string;
export function selectFiles(entries: Entry[], opts?: SelectOpts): Selection;
export function makeTar(files: { path: string; data: Buffer; exec?: boolean }[]): Buffer;
export function makeTgz(files: { path: string; data: Buffer; exec?: boolean }[]): Buffer;
export function sha256(buf: Buffer | string): string;
export function cacheKey(lock: string | Buffer): string;
export function buildJobArgv(cmd: string[], opts?: { noDeps?: boolean }): string[];
export function buildSubmitArgs(o: SubmitOpts): string[];
export function remoteOutPath(p: string): string;
export function localOutPath(p: string): string;
export function splitNul(s: string): string[];
export interface JobqResult { code: number; stdout: string; stderr: string }
export function submitJob(
  deps: { jobq(args: string[]): JobqResult; writeTarball(buf: Buffer, sha: string): string },
  pack: { tgz: Buffer; sha: string },
  o: Omit<SubmitOpts, 'tarPath' | 'argv'> & { cmd: string[]; noDeps?: boolean },
): number;
export interface PackIO {
  listFiles(): string[];
  lstat(p: string): { size: number; symlink: boolean } | null;
  read(p: string): Buffer;
  isExec(p: string): boolean;
}
export function packRepo(io: PackIO, opts?: SelectOpts & { maxTotalBytes?: number }): {
  tgz: Buffer; sha: string; files: string[]; skipped: Selection['skipped']; refused: Selection['refused']; bytes: number;
};
