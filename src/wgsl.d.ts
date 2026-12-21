// WGSL kernel files are imported as raw strings (Vite `?raw`) so the demo's
// "view kernel source" renders the exact shipped artifact.
declare module '*.wgsl?raw' {
  const source: string;
  export default source;
}
