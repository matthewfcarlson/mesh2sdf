/**
 * "Export shader" card in the 3D view: downloads the fitted tree compiled to
 * a WGSL map() function, a Shadertoy-ready GLSL shader, or a single-file
 * WebGPU HTML page (src/rpn/export-shader.ts). Markup lives in index.html
 * (#export-*).
 */

import { exportFileInfo, exportShader, type ExportOptions } from '../rpn/export-shader';
import type { FitView } from './fit-view';

const byId = <T extends HTMLElement>(id: string) => {
  const e = document.getElementById(id);
  if (!e) throw new Error(`missing element #${id}`);
  return e as T;
};

export interface ExportPanel {
  /** Attach to a fit (or null to disable the buttons). */
  setTarget(fv: FitView | null): void;
}

function download(text: string, name: string, mime: string): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

export function createExportPanel(baseName: () => string = () => 'sdf-fit'): ExportPanel {
  const buttons: [HTMLButtonElement, Pick<ExportOptions, 'language' | 'target'>][] = [
    [byId('export-wgsl'), { language: 'wgsl', target: 'function' }],
    [byId('export-glsl'), { language: 'glsl', target: 'shadertoy' }],
    [byId('export-html'), { language: 'wgsl', target: 'standalone-html' }],
  ];
  const status = byId('export-status');
  let target: FitView | null = null;
  for (const [btn, kind] of buttons) {
    btn.addEventListener('click', () => {
      if (!target) return;
      try {
        const cam = target.view.getCamera();
        const text = exportShader(target.fittedTree, {
          ...kind, bounds: target.bounds, title: baseName(),
          camera: { azimuth: cam.azimuth, elevation: cam.elevation, distance: cam.distance },
        });
        const { name, mime } = exportFileInfo(kind, baseName());
        download(text, name, mime);
        status.textContent = `Saved ${name} (${(text.length / 1024).toFixed(1)} KB)`;
      } catch (e) {
        status.textContent = `Export failed: ${e instanceof Error ? e.message : String(e)}`;
      }
    });
  }
  return {
    setTarget(fv) {
      target = fv;
      for (const [btn] of buttons) btn.disabled = !fv;
      status.textContent = '';
    },
  };
}
