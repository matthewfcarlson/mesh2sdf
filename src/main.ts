/**
 * SDF Mesh Approximation - Main Entry Point
 */

import { surfaceChamfer } from './fit/surface-chamfer';
import { initWebGPU, GPUContext, WebGPUError } from './webgpu';
import {
  loadOBJFromFile,
  loadOBJFromURL,
  loadSTLFromFile,
  loadSTLFromURL,
  computeMeshDiagnostics,
  Mesh,
  MeshDiagnostics,
} from './mesh';
import { SliceViewer, SliceAxis, ViewMode } from './viz';
import { computeDistanceField, readDistanceFieldData, DistanceField, SignMode } from './sdf';
import { SdfEvaluator, FieldComparator } from './rpn';
import { formatProgram, listPrimitives } from './fit/describe';
import { FitView, queryFitViewElements } from './ui/fit-view';
import { createAnimationPanel, type AnimationPanel } from './ui/animation-panel';
import { createExportPanel, type ExportPanel } from './ui/export-panel';
import { setupTabs, type Tabs } from './ui/tabs';
import { isWorkerResponse, type FitRequest, type FitResultMessage, type FitSettings, type WorkerResponse } from './fit/worker-protocol';
import { runFitRequest } from './fit-gpu/run-fit-request';
import { GpuRefiner } from './fit-gpu/refiner';

// UI Elements
let canvas: HTMLCanvasElement;
let fileInput: HTMLInputElement;
let resolutionSelect: HTMLSelectElement;
let computeBtn: HTMLButtonElement;
let sampleSelect: HTMLSelectElement;
let axisSelect: HTMLSelectElement;
let sliceInput: HTMLInputElement;
let sliceLabel: HTMLElement;
let statusDiv: HTMLElement;
let errorDiv: HTMLElement;
let meshWarningDiv: HTMLElement;
let fitBtn: HTMLButtonElement;
let fitCancelBtn: HTMLButtonElement;
let fitInfo: HTMLElement;
let fitMaxPrims: HTMLInputElement;
let fitTarget: HTMLInputElement;
let fitResSelect: HTMLSelectElement;
let fitGpuCheckbox: HTMLInputElement;
let fitSamplingSelect: HTMLSelectElement;
let fitFarWeightSelect: HTMLSelectElement;
let viewModeSelect: HTMLSelectElement;

// State
let gpuContext: GPUContext | null = null;
let currentMesh: Mesh | null = null;
let currentDiagnostics: MeshDiagnostics | null = null;
let currentDistanceField: DistanceField | null = null;
let sliceViewer: SliceViewer | null = null;
let fitWorker: Worker | null = null;
/** Main-thread GPU fit (when the worker has no WebGPU); aborting cancels it between GPU batches */
let fitMainAbort: AbortController | null = null;
let mainRefiner: GpuRefiner | null = null;
const fitRunning = () => fitWorker !== null || fitMainAbort !== null;
let stopFitTick: (() => void) | null = null;
let fittedBuffer: GPUBuffer | null = null;
let evaluator: SdfEvaluator | null = null;
let comparator: FieldComparator | null = null;
let fitView: FitView | null = null;
let animationPanel: AnimationPanel | null = null;
let exportPanel: ExportPanel | null = null;
let tabs: Tabs | null = null;
let currentMeshName = 'mesh';

function setStatus(message: string): void {
  statusDiv.textContent = message;
  console.log('[Status]', message);
}

function showError(message: string): void {
  errorDiv.textContent = message;
  errorDiv.style.display = 'block';
  console.error('[Error]', message);
}

function clearError(): void {
  errorDiv.style.display = 'none';
}

/**
 * Show a warning when the mesh is not watertight, naming the sign mode that
 * was (or will be) used. Pass `signMode` once a field has been computed.
 */
function updateMeshWarning(signMode?: SignMode): void {
  const d = currentDiagnostics;
  if (!d || d.isWatertight) {
    meshWarningDiv.style.display = 'none';
    meshWarningDiv.textContent = '';
    return;
  }
  const problems: string[] = [];
  if (d.boundaryEdgeCount) problems.push(`${d.boundaryEdgeCount} boundary edges`);
  if (d.nonManifoldEdgeCount) problems.push(`${d.nonManifoldEdgeCount} non-manifold edges`);
  if (d.inconsistentEdgeCount) problems.push(`${d.inconsistentEdgeCount} inconsistently oriented edges`);
  if (d.signedVolume <= 0) problems.push('non-positive signed volume');
  const mode = signMode ?? 'winding';
  const modeText =
    mode === 'winding'
      ? 'generalized winding number (robust to holes)'
      : 'angle-weighted pseudonormals (may be wrong near holes)';
  meshWarningDiv.textContent =
    `Warning: mesh is not watertight (${problems.join(', ')}). ` +
    `Sign mode${signMode ? '' : ' (on compute)'}: ${modeText}.`;
  meshWarningDiv.style.display = 'block';
}

function setMesh(mesh: Mesh): Mesh {
  currentMesh = mesh;
  currentDiagnostics = computeMeshDiagnostics(mesh);
  updateMeshWarning();
  return mesh;
}

function updateUI(): void {
  const canCompute = gpuContext !== null && currentMesh !== null;
  computeBtn.disabled = !canCompute; // recomputing mid-fit cancels the fit
  fitBtn.disabled = currentDistanceField === null || fitRunning();
  fitCancelBtn.style.display = fitRunning() ? 'block' : 'none';
}

function disposeFitView(): void {
  animationPanel?.setTarget(null); // cancels playback / recording before GPU resources go away
  exportPanel?.setTarget(null);
  fitView?.destroy();
  fitView = null;
  tabs?.setEnabled('3d', false);
  document.getElementById('fit-panels')!.hidden = true;
}

function clearFit(): void {
  disposeFitView();
  fittedBuffer?.destroy();
  fittedBuffer = null;
  sliceViewer?.setFitted(null);
  fitInfo.style.display = 'none';
  fitInfo.textContent = '';
  for (const o of Array.from(viewModeSelect.options)) o.disabled = o.value !== 'reference';
  viewModeSelect.value = 'reference';
}

function cancelFit(): void {
  if (!fitRunning()) return;
  fitWorker?.terminate();
  fitWorker = null;
  fitMainAbort?.abort();
  fitMainAbort = null;
  stopFitTick?.();
  stopFitTick = null;
  fitInfo.style.display = 'none';
  fitInfo.textContent = '';
  setStatus('Fit cancelled');
  updateUI();
}

async function finishFit(res: FitResultMessage): Promise<void> {
  const df = currentDistanceField;
  if (!gpuContext || !df || !sliceViewer) return;
  const device = gpuContext.device;
  evaluator ??= new SdfEvaluator(device);
  comparator ??= new FieldComparator(device);
  const buf = evaluator.evaluateToBuffer(res.program, df.bounds, df.resolution);
  fittedBuffer?.destroy();
  fittedBuffer = buf;
  sliceViewer.setFitted(buf);
  const loss = await comparator.compare(df.texture, buf, df.resolution, 2 * df.voxelSize);
  for (const o of Array.from(viewModeSelect.options)) o.disabled = false;
  viewModeSelect.value = 'fitted';
  renderSlice();
  disposeFitView();
  document.getElementById('fit-panels')!.hidden = false;
  tabs?.setEnabled('3d', true);
  tabs?.select('3d'); // the view needs to be visible to size itself
  try {
    fitView = new FitView(device, df, df.bounds, res.tree, res.program, queryFitViewElements());
    animationPanel?.setTarget(fitView);
    exportPanel?.setTarget(fitView);
  } catch (e) {
    showError(`3D view failed: ${e instanceof Error ? e.message : e}`);
  }
  const vs = df.voxelSize;
  const rms = Math.sqrt(loss.mse);
  const near = Math.sqrt(loss.nearSurfaceMse);
  // surface Chamfer (mean of precision + recall) in fit-grid voxels; reduced sampling, main thread
  let chamferText = '';
  if (currentMesh) {
    await new Promise((r) => setTimeout(r, 0)); // let the 3D view paint first
    chamferText = `${surfaceChamfer(currentMesh, res.tree, vs).chamferVox.toFixed(2)}`;
  }
  fitInfo.textContent =
    `Loss (${df.resolution}^3 grid, GPU compare)\n` +
    (chamferText ? `  Surface Chamfer ${chamferText} vox (mean of precision + recall; fit-grid voxels)\n` : '') +
    `  RMS ${rms.toPrecision(3)} (${(rms / vs).toFixed(2)} vox), max ${loss.maxError.toPrecision(3)} (${(loss.maxError / vs).toFixed(2)} vox)\n` +
    `  near-surface RMS ${near.toPrecision(3)} (${(near / vs).toFixed(2)} vox)\n` +
    `Primitives (${listPrimitives(res.tree).length}):\n` +
    listPrimitives(res.tree).map((p) => `  ${p}`).join('\n') +
    `\nProgram (${res.instructionCount} instr):\n  ${formatProgram(res.tree)}`;
  fitInfo.style.display = 'block';
  setStatus(
    `Fit done in ${(res.elapsedMs / 1000).toFixed(1)}s on ${res.fitResolution}^3 grid` +
      `${res.backend ? ` (${res.backend.toUpperCase()}${res.sampling ? `, ${res.sampling} samples` : ''}` +
        `${res.farFieldWeight ? `, far-field weight ${res.farFieldWeight}` : ''})` : ''}; ` +
      (chamferText ? `surface Chamfer ${chamferText} voxels` : `RMS ${(rms / vs).toFixed(2)} voxels`)
  );
}

function handleFit(): void {
  const df = currentDistanceField;
  const meshAtFit = currentMesh;
  if (!gpuContext || !df || fitRunning()) return;
  clearError();
  clearFit();
  const worker = new Worker(new URL('./fit/worker.ts', import.meta.url), { type: 'module' });
  fitWorker = worker;
  const started = performance.now();
  let lastProgress = '';
  const progressLog: string[] = [];
  // the fit is current while its worker (or its main-thread abort controller) is the active one
  let mainAbort: AbortController | null = null;
  const current = () => (mainAbort ? fitMainAbort === mainAbort : fitWorker === worker);
  const tick = window.setInterval(() => {
    if (current()) {
      setStatus(
        `Fitting... ${((performance.now() - started) / 1000).toFixed(0)}s elapsed` +
          (lastProgress ? ` - ${lastProgress}` : '')
      );
    }
  }, 500);
  stopFitTick = () => window.clearInterval(tick);
  const done = () => {
    window.clearInterval(tick);
    if (current()) {
      stopFitTick = null;
      worker.terminate();
      if (fitWorker === worker) fitWorker = null;
      if (mainAbort && fitMainAbort === mainAbort) fitMainAbort = null;
    }
    updateUI();
  };
  const settings: FitSettings = {
    maxPrimitives: parseInt(fitMaxPrims.value, 10),
    targetVoxels: parseFloat(fitTarget.value),
    maxFitResolution: parseInt(fitResSelect.value, 10),
    symmetry: (document.getElementById('fit-symmetry') as HTMLSelectElement).value as FitSettings['symmetry'],
    backend: fitGpuCheckbox.checked && !fitGpuCheckbox.disabled ? 'gpu' : 'cpu',
    sampling: fitSamplingSelect.value as FitSettings['sampling'],
    farFieldWeight: fitFarWeightSelect.value === 'auto' ? undefined : parseFloat(fitFarWeightSelect.value),
  };
  const readRequest = async (): Promise<FitRequest> => ({
    type: 'fit', data: await readDistanceFieldData(gpuContext!, df), resolution: df.resolution, bounds: df.bounds, settings,
    // mesh-derived samples need the mesh in the worker (copies: the buffers are transferred)
    mesh: settings.sampling !== 'grid' && meshAtFit
      ? { vertices: meshAtFit.vertices.slice(), indices: meshAtFit.indices.slice() } : undefined,
  });
  /** No WebGPU in the worker: run the GPU fit on this thread (async between GPU batches, cancellable). */
  const runOnMainThread = () => {
    worker.terminate();
    if (fitWorker === worker) fitWorker = null;
    mainAbort = new AbortController();
    fitMainAbort = mainAbort;
    const abort = mainAbort;
    lastProgress = 'running the GPU fit on the main thread (no WebGPU in workers)';
    console.info('[fit] running the GPU fit on the main thread');
    readRequest()
      .then((req) => {
        if (abort.signal.aborted) return;
        mainRefiner ??= new GpuRefiner(gpuContext!.device);
        return runFitRequest(req, (m) => { if (!abort.signal.aborted) onMessage(m); }, { refiner: mainRefiner, signal: abort.signal });
      })
      .catch((e) => {
        if (abort.signal.aborted) return; // cancelled
        showError(`Fit failed: ${e instanceof Error ? e.message : e}`);
        done();
      });
  };
  const onMessage = (m: WorkerResponse) => {
    if (m.type === 'progress') {
      lastProgress = m.message;
      setStatus(`Fit: ${m.message}`);
      // list depth changes and accepted primitives while the search runs
      if (m.event && (m.event.type !== 'candidate' || m.event.accepted)) {
        progressLog.push(m.message);
        fitInfo.textContent = `Search progress:\n${progressLog.slice(-16).map((l) => `  ${l}`).join('\n')}`;
        fitInfo.style.display = 'block';
      }
    } else if (m.type === 'error') {
      if (m.code === 'no-worker-gpu' && current()) {
        runOnMainThread();
        return;
      }
      showError(`Fit failed: ${m.message}`);
      done();
    } else {
      window.clearInterval(tick);
      done();
      finishFit(m).catch((e) => showError(`Fit evaluation failed: ${e instanceof Error ? e.message : e}`));
    }
  };
  worker.onmessage = (ev: MessageEvent) => {
    if (isWorkerResponse(ev.data) && fitWorker === worker) onMessage(ev.data);
  };
  worker.onerror = (e) => {
    showError(`Fit worker error: ${e.message}`);
    done();
  };
  updateUI();
  // ?fitMainThread: run the GPU fit on this thread even if the worker has WebGPU (exercises the fallback)
  if (settings.backend === 'gpu' && new URLSearchParams(location.search).has('fitMainThread')) {
    runOnMainThread();
    return;
  }
  setStatus('Reading back reference field...');
  readRequest()
    .then((req) => {
      if (fitWorker !== worker) return; // cancelled
      worker.postMessage(req, [req.data.buffer, ...(req.mesh ? [req.mesh.vertices.buffer, req.mesh.indices.buffer] : [])]);
      setStatus('Fitting...');
    })
    .catch((e) => {
      if (fitWorker !== worker) return; // cancelled (e.g. field recomputed) while reading back
      showError(`Readback failed: ${e instanceof Error ? e.message : e}`);
      done();
    });
}

async function handleFileLoad(event: Event): Promise<void> {
  const target = event.target as HTMLInputElement;
  const file = target.files?.[0];

  if (!file) {
    return;
  }

  clearError();
  setStatus(`Loading ${file.name}...`);

  try {
    const mesh = setMesh(
      file.name.toLowerCase().endsWith('.stl')
        ? await loadSTLFromFile(file)
        : await loadOBJFromFile(file)
    );
    sampleSelect.value = '';
    currentMeshName = file.name.replace(/\.[^.]+$/, '');
    setStatus(
      `Loaded mesh: ${mesh.triangleCount} triangles, ` +
        `${mesh.vertices.length / 3} vertices`
    );
    updateUI();
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    showError(`Failed to load mesh: ${message}`);
    setStatus('Ready');
  }
}

async function handleSampleLoad(): Promise<void> {
  const name = sampleSelect.value;
  if (!name) return;
  clearError();
  setStatus(`Loading ${name}...`);
  try {
    const url = `/meshes/${name}`;
    const mesh = setMesh(
      name.toLowerCase().endsWith('.stl') ? await loadSTLFromURL(url) : await loadOBJFromURL(url)
    );
    fileInput.value = '';
    currentMeshName = name.replace(/\.[^.]+$/, '');
    setStatus(
      `Loaded mesh: ${mesh.triangleCount} triangles, ` +
        `${mesh.vertices.length / 3} vertices`
    );
    updateUI();
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    showError(`Failed to load mesh: ${message}`);
    setStatus('Ready');
  }
}

function renderSlice(): void {
  if (!sliceViewer || !currentDistanceField) return;
  const slice = parseInt(sliceInput.value, 10);
  sliceLabel.textContent = `${slice} / ${currentDistanceField.resolution - 1}`;
  sliceViewer.render(parseInt(axisSelect.value, 10) as SliceAxis, slice, viewModeSelect.value as ViewMode);
}

async function handleCompute(): Promise<void> {
  if (!gpuContext || !currentMesh) {
    return;
  }

  clearError();
  const resolution = parseInt(resolutionSelect.value, 10);
  cancelFit();
  clearFit();
  setStatus(`Computing distance field (${resolution}³)...`);
  computeBtn.disabled = true;
  fitBtn.disabled = true;

  try {
    const startTime = performance.now();

    // Clean up previous distance field
    if (currentDistanceField) {
      currentDistanceField.texture.destroy();
      currentDistanceField = null;
    }

    currentDistanceField = await computeDistanceField(gpuContext, currentMesh, {
      resolution,
      signMode: 'auto',
    });
    updateMeshWarning(currentDistanceField.signMode);

    if (sliceViewer) {
      sliceViewer.setField(currentDistanceField);
      sliceInput.max = String(resolution - 1);
      sliceInput.value = String(Math.floor(resolution / 2));
      sliceInput.disabled = false;
      axisSelect.disabled = false;
      renderSlice();
    }

    const elapsed = performance.now() - startTime;
    setStatus(
      `Distance field computed in ${elapsed.toFixed(1)}ms ` +
        `(${resolution}³ = ${resolution ** 3} voxels, sign: ${currentDistanceField.signMode})`
    );
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    showError(`Compute failed: ${message}`);
    setStatus('Ready');
  } finally {
    updateUI();
  }
}

async function init(): Promise<void> {
  // Get UI elements
  canvas = document.getElementById('canvas') as HTMLCanvasElement;
  fileInput = document.getElementById('mesh-file') as HTMLInputElement;
  resolutionSelect = document.getElementById('resolution') as HTMLSelectElement;
  computeBtn = document.getElementById('compute-btn') as HTMLButtonElement;
  sampleSelect = document.getElementById('sample-mesh') as HTMLSelectElement;
  axisSelect = document.getElementById('slice-axis') as HTMLSelectElement;
  sliceInput = document.getElementById('slice-pos') as HTMLInputElement;
  sliceLabel = document.getElementById('slice-label') as HTMLElement;
  statusDiv = document.getElementById('status') as HTMLElement;
  errorDiv = document.getElementById('error') as HTMLElement;
  meshWarningDiv = document.getElementById('mesh-warning') as HTMLElement;
  fitBtn = document.getElementById('fit-btn') as HTMLButtonElement;
  fitCancelBtn = document.getElementById('fit-cancel-btn') as HTMLButtonElement;
  fitInfo = document.getElementById('fit-info') as HTMLElement;
  fitMaxPrims = document.getElementById('fit-max-prims') as HTMLInputElement;
  fitTarget = document.getElementById('fit-target') as HTMLInputElement;
  fitResSelect = document.getElementById('fit-res') as HTMLSelectElement;
  fitGpuCheckbox = document.getElementById('fit-gpu') as HTMLInputElement;
  fitSamplingSelect = document.getElementById('fit-sampling') as HTMLSelectElement;
  fitFarWeightSelect = document.getElementById('fit-far-weight') as HTMLSelectElement;
  // the far-field weight has no effect on surface-only samples
  const syncFarWeight = () => { fitFarWeightSelect.disabled = fitSamplingSelect.value === 'surface'; };
  fitSamplingSelect.addEventListener('change', syncFarWeight);
  syncFarWeight();
  viewModeSelect = document.getElementById('view-mode') as HTMLSelectElement;

  // Set up event listeners
  fileInput.addEventListener('change', handleFileLoad);
  computeBtn.addEventListener('click', handleCompute);
  sampleSelect.addEventListener('change', handleSampleLoad);
  axisSelect.addEventListener('change', renderSlice);
  sliceInput.addEventListener('input', renderSlice);
  viewModeSelect.addEventListener('change', renderSlice);
  fitBtn.addEventListener('click', handleFit);
  fitCancelBtn.addEventListener('click', cancelFit);
  tabs = setupTabs([
    { id: 'slice', tab: document.getElementById('tab-slice')!, pane: document.getElementById('slice-pane')! },
    { id: '3d', tab: document.getElementById('tab-3d')!, pane: document.getElementById('view3d-pane')! },
  ], (id) => { if (id === '3d') fitView?.resizeAndRender(); else renderSlice(); });
  animationPanel = createAnimationPanel(() => `${currentMeshName}-fit`);
  exportPanel = createExportPanel(() => `${currentMeshName}-fit`);

  // Initialize WebGPU
  setStatus('Initializing WebGPU...');

  try {
    gpuContext = await initWebGPU(canvas);
    sliceViewer = new SliceViewer(gpuContext);
    // GPU fitting is on by default whenever WebGPU works
    fitGpuCheckbox.disabled = false;
    fitGpuCheckbox.checked = true;
    setStatus('WebGPU ready. Load a mesh to begin.');
  } catch (err) {
    if (err instanceof WebGPUError) {
      showError(err.message);
    } else {
      showError('Failed to initialize WebGPU');
    }
    setStatus('WebGPU unavailable');
  }

  updateUI();
}

// Start the application
init().catch((err) => {
  console.error('Initialization failed:', err);
});
