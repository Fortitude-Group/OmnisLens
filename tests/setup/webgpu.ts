// Vitest setup. WebGPU-dependent suites require a browser/Dawn provider exposing
// `navigator.gpu`. Under the default node environment that is absent, so those
// suites detect it and skip rather than fail — pure-CPU suites (tokeniser, convert
// fixtures, annotation parsing) run everywhere.
//
// To run the GPU suites, provide a WebGPU-capable runner (e.g. @vitest/browser with
// Chrome, or a Dawn/node-webgpu binding) and set FOWGPU_WEBGPU=1.

export const hasWebGPU: boolean =
  typeof navigator !== 'undefined' && typeof navigator.gpu !== 'undefined';

export const webgpuEnabled: boolean = hasWebGPU || process.env.FOWGPU_WEBGPU === '1';

if (!webgpuEnabled) {
  // Surfaced once so a green run that skipped GPU suites is never mistaken for full coverage.
  console.info('[fowgpu tests] WebGPU provider absent — GPU-dependent suites will skip.');
}
