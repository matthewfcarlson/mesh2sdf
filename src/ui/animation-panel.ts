/**
 * Build-up animation panel: preview playback on the page's 3D view and
 * recording (WebCodecs MP4/WebM with MediaRecorder fallback, or PNG zip) on a separate offscreen canvas, so the on-page
 * view keeps its size. Markup lives in index.html (#anim-*).
 */

import { RaymarchView } from '../viz';
import { captureFramesPNG, downloadBlob, frameName, pickVideoMimeType, recordCanvas, zipFrames } from '../viz/recorder';
import { encodeCanvasVideo, isVideoEncoderAvailable, pickVideoCodec } from '../viz/video-encode';
import {
  DEFAULT_ANIMATION_SETTINGS, formatDuration, outputFilename, parseResolution, planAnimation, resolveAnimationSettings,
  suggestedTiming, type AnimationSettings,
} from './animation-plan';
import { makeFrameApplier, type FitView } from './fit-view';

const byId = <T extends HTMLElement>(id: string) => {
  const e = document.getElementById(id);
  if (!e) throw new Error(`missing element #${id}`);
  return e as T;
};

export interface AnimationPanel {
  /** Attach to a fit (or null when there is none; cancels any recording and playback). */
  setTarget(fv: FitView | null): void;
}

export function createAnimationPanel(baseName: () => string = () => 'sdf-fit'): AnimationPanel {
  const el = {
    play: byId<HTMLButtonElement>('anim-play'),
    restart: byId<HTMLButtonElement>('anim-restart'),
    seconds: byId<HTMLInputElement>('anim-seconds'),
    batch: byId<HTMLInputElement>('anim-batch'),
    hold: byId<HTMLInputElement>('anim-hold'),
    finalHold: byId<HTMLInputElement>('anim-final-hold'),
    spin: byId<HTMLInputElement>('anim-spin'),
    elevation: byId<HTMLInputElement>('anim-elevation'),
    fps: byId<HTMLSelectElement>('anim-fps'),
    res: byId<HTMLSelectElement>('anim-res'),
    highlight: byId<HTMLInputElement>('anim-highlight'),
    summary: byId('anim-summary'),
    record: byId<HTMLButtonElement>('anim-record'),
    png: byId<HTMLButtonElement>('anim-png'),
    cancel: byId<HTMLButtonElement>('anim-cancel'),
    download: byId<HTMLButtonElement>('anim-download'),
    progress: byId<HTMLProgressElement>('anim-progress'),
    status: byId('anim-status'),
  };
  const inputs = [el.seconds, el.batch, el.hold, el.finalHold, el.spin, el.elevation, el.fps, el.res, el.highlight];
  // WebCodecs (exact frames) when available; MediaRecorder (real-time capture, may drop frames) otherwise.
  const webCodecs = isVideoEncoderAvailable();
  const videoSupported = webCodecs
    || (pickVideoMimeType() !== null && typeof HTMLCanvasElement.prototype.captureStream === 'function');

  let target: FitView | null = null;
  let playing = false;
  let raf = 0;
  let elapsed = 0; // seconds into the sequence
  let lastTick = 0;
  let recording: AbortController | null = null;
  let lastVideo: Blob | null = null;
  // Timing follows the primitive count until the user edits it.
  let timingEdited = false;
  for (const i of [el.seconds, el.hold, el.batch]) i.addEventListener('input', () => { timingEdited = true; });

  const readSettings = (): AnimationSettings => {
    const r = parseResolution(el.res.value);
    return resolveAnimationSettings({
      secondsPerPrimitive: parseFloat(el.seconds.value),
      primitivesPerStep: parseInt(el.batch.value, 10),
      holdSeconds: parseFloat(el.hold.value),
      finalHoldSeconds: parseFloat(el.finalHold.value),
      spinDegreesPerSecond: parseFloat(el.spin.value),
      elevation: parseFloat(el.elevation.value),
      fps: parseInt(el.fps.value, 10),
      width: r?.width ?? DEFAULT_ANIMATION_SETTINGS.width,
      height: r?.height ?? DEFAULT_ANIMATION_SETTINGS.height,
      highlightNewest: el.highlight.checked,
    });
  };

  const refresh = (): void => {
    const has = target !== null;
    const rec = recording !== null;
    el.play.disabled = !has || rec;
    el.restart.disabled = !has || rec;
    el.play.textContent = playing ? 'Pause' : 'Play';
    el.record.disabled = !has || rec || !videoSupported;
    el.record.title = videoSupported ? '' : 'Neither WebCodecs VideoEncoder nor MediaRecorder is supported in this browser';
    el.png.disabled = !has || rec;
    el.cancel.style.display = rec ? 'block' : 'none';
    el.progress.style.display = rec ? 'block' : 'none';
    el.download.disabled = !lastVideo || rec;
    for (const i of inputs) i.disabled = rec;
    const n = target?.stepCount ?? 0;
    if (n > 0) {
      const s = readSettings();
      const p = planAnimation(s, n);
      el.summary.textContent = p.tooLong
        ? `${p.frameCount} frames: too long, reduce time or fps`
        : `${p.primitivesPerStep > 1 ? `${p.stepCount} steps of ${p.primitivesPerStep} primitives, ${p.framesPerStep} frames per step` : `${p.framesPerStep} frames per primitive`}, `
          + `${p.frameCount} frames, ${formatDuration(p.duration)} at ${s.fps} fps`;
    } else {
      el.summary.textContent = 'Run a fit to enable the animation.';
    }
  };

  const stopLoop = (): void => {
    if (raf) cancelAnimationFrame(raf);
    raf = 0;
  };

  const pause = (): void => {
    if (!playing) return;
    playing = false;
    stopLoop();
    target?.setBusy(false);
    target?.settle();
    refresh();
  };

  const startPlayback = (fromStart: boolean): void => {
    const fv = target;
    if (!fv || recording) return;
    const s = readSettings();
    const plan = planAnimation(s, fv.stepCount, fv.azimuth);
    if (plan.tooLong) { refresh(); return; }
    if (fromStart || elapsed >= plan.duration) elapsed = 0;
    // resuming after a pause re-reads settings; the sequence start azimuth follows the current camera
    const apply = fv.makePlaybackApplier(s.highlightNewest, plan.primitivesPerStep);
    playing = true;
    fv.setBusy(true);
    lastTick = performance.now();
    const tick = (now: number) => {
      if (!playing || target !== fv) return;
      elapsed += (now - lastTick) / 1000;
      lastTick = now;
      const idx = Math.floor(elapsed * s.fps);
      if (idx >= plan.frameCount) {
        apply(plan.sequencer.frameAt(plan.frameCount - 1));
        playing = false;
        raf = 0;
        elapsed = 0;
        fv.setBusy(false);
        fv.settle();
        refresh();
        return;
      }
      apply(plan.sequencer.frameAt(idx));
      raf = requestAnimationFrame(tick);
    };
    fv.onUserInteract = () => pause();
    raf = requestAnimationFrame(tick);
    refresh();
  };

  async function record(kind: 'video' | 'png'): Promise<void> {
    const fv = target;
    if (!fv || recording) return;
    pause();
    const s = readSettings();
    const plan = planAnimation(s, fv.stepCount, fv.azimuth);
    if (plan.tooLong) { refresh(); return; }
    const ctl = new AbortController();
    recording = ctl;
    lastVideo = kind === 'video' ? null : lastVideo;
    fv.setBusy(true);
    el.progress.value = 0;
    el.progress.max = plan.frameCount;
    el.status.textContent = `Recording ${plan.frameCount} frames at ${s.width}x${s.height}...`;
    refresh();

    const off = document.createElement('canvas');
    off.width = s.width;
    off.height = s.height;
    off.style.cssText = 'position:fixed;left:-99999px;top:0;pointer-events:none;';
    document.body.appendChild(off);
    let recView: RaymarchView | null = null;
    const base = baseName();
    try {
      recView = new RaymarchView(fv.device, off);
      recView.setStyle(fv.getStyle());
      recView.setProgram(fv.programs[fv.programs.length - 1], fv.bounds);
      recView.setReference(fv.reference);
      recView.setCamera(fv.view.getCamera());
      const apply = makeFrameApplier(recView, fv.programs, s.highlightNewest, plan.primitivesPerStep);
      const renderFrame = (i: number) => apply(plan.sequencer.frameAt(i));
      const onProgress = (done: number, total: number) => {
        el.progress.value = done;
        el.status.textContent = `${kind === 'video' ? 'Recording' : 'Rendering'} frame ${done} / ${total}`;
      };
      const codec = kind === 'video' && webCodecs ? await pickVideoCodec(s.width, s.height, s.fps) : null;
      if (codec) {
        el.status.textContent = `Encoding ${plan.frameCount} frames at ${s.width}x${s.height} with ${codec.label} [${codec.codec}]...`;
        const onEncodeProgress = (done: number, total: number) => {
          el.progress.value = done;
          el.status.textContent = `Encoding frame ${done} / ${total} (${codec.label})`;
        };
        const v = await encodeCanvasVideo(off, { frames: plan.frameCount, fps: s.fps, codec, signal: ctl.signal, onProgress: onEncodeProgress }, renderFrame);
        if (ctl.signal.aborted) throw new DOMException('aborted', 'AbortError');
        lastVideo = v.blob;
        el.status.textContent = `Encoded ${v.frames} frames, ${formatDuration(v.duration)} ${codec.label} [${codec.codec}], `
          + `${(v.blob.size / 1024).toFixed(0)} KiB in ${v.encodeSeconds.toFixed(1)}s. Ready to download.`;
      } else if (kind === 'video') {
        const blob = await recordCanvas(off, { frames: plan.frameCount, fps: s.fps, signal: ctl.signal, onProgress }, renderFrame);
        if (ctl.signal.aborted) throw new DOMException('aborted', 'AbortError');
        lastVideo = blob;
        el.status.textContent = `Recorded ${formatDuration(plan.duration)} (${(blob.size / 1024).toFixed(0)} KiB ${blob.type || 'video'}, `
          + 'MediaRecorder real-time capture). Ready to download.';
      } else {
        const frames = await captureFramesPNG(off, { frames: plan.frameCount, signal: ctl.signal, onProgress }, renderFrame);
        el.status.textContent = 'Zipping frames...';
        const zip = await zipFrames(frames, 'frame-');
        if (ctl.signal.aborted) throw new DOMException('aborted', 'AbortError');
        downloadBlob(zip, outputFilename(`${base}-frames`, 'zip', s));
        el.status.textContent = `Downloaded ${frames.length} PNG frames (${frameName(0, frames.length)} ...), ${(zip.size / 1024).toFixed(0)} KiB zip.`;
      }
    } catch (e) {
      el.status.textContent = e instanceof DOMException && e.name === 'AbortError'
        ? 'Recording cancelled.'
        : `Recording failed: ${e instanceof Error ? e.message : String(e)}`;
    } finally {
      recView?.destroy();
      off.remove();
      if (recording === ctl) recording = null;
      if (target === fv) { fv.setBusy(false); fv.settle(); }
      refresh();
    }
  }

  el.play.addEventListener('click', () => (playing ? pause() : startPlayback(false)));
  el.restart.addEventListener('click', () => { pause(); startPlayback(true); });
  el.record.addEventListener('click', () => void record('video'));
  el.png.addEventListener('click', () => void record('png'));
  el.cancel.addEventListener('click', () => recording?.abort());
  el.download.addEventListener('click', () => {
    if (!lastVideo) return;
    const ext = lastVideo.type.includes('mp4') ? 'mp4' : 'webm';
    downloadBlob(lastVideo, outputFilename(baseName(), ext, readSettings()));
  });
  for (const i of inputs) i.addEventListener('input', refresh);
  for (const i of inputs) i.addEventListener('change', refresh);
  refresh();

  return {
    setTarget(fv) {
      if (target === fv) return;
      recording?.abort();
      stopLoop();
      playing = false;
      elapsed = 0;
      if (target) target.onUserInteract = null;
      target = fv;
      lastVideo = null;
      if (fv && !timingEdited) {
        const t = suggestedTiming(fv.stepCount);
        el.seconds.value = String(t.secondsPerPrimitive);
        el.hold.value = String(t.holdSeconds);
        el.batch.value = String(t.primitivesPerStep);
      }
      if (!fv) el.status.textContent = '';
      refresh();
    },
  };
}
