/**
 * SDF Mesh Approximation - Main Entry Point
 */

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
import { SliceViewer, SliceAxis } from './viz';
import { computeDistanceField, DistanceField, SignMode } from './sdf';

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

// State
let gpuContext: GPUContext | null = null;
let currentMesh: Mesh | null = null;
let currentDiagnostics: MeshDiagnostics | null = null;
let currentDistanceField: DistanceField | null = null;
let sliceViewer: SliceViewer | null = null;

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
  computeBtn.disabled = !canCompute;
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
  sliceViewer.render(parseInt(axisSelect.value, 10) as SliceAxis, slice);
}

async function handleCompute(): Promise<void> {
  if (!gpuContext || !currentMesh) {
    return;
  }

  clearError();
  const resolution = parseInt(resolutionSelect.value, 10);
  setStatus(`Computing distance field (${resolution}³)...`);
  computeBtn.disabled = true;

  try {
    const startTime = performance.now();

    // Clean up previous distance field
    if (currentDistanceField) {
      currentDistanceField.texture.destroy();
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

  // Set up event listeners
  fileInput.addEventListener('change', handleFileLoad);
  computeBtn.addEventListener('click', handleCompute);
  sampleSelect.addEventListener('change', handleSampleLoad);
  axisSelect.addEventListener('change', renderSlice);
  sliceInput.addEventListener('input', renderSlice);

  // Initialize WebGPU
  setStatus('Initializing WebGPU...');

  try {
    gpuContext = await initWebGPU(canvas);
    sliceViewer = new SliceViewer(gpuContext);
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
