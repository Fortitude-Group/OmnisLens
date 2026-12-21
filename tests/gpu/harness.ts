// Shared helpers for WGSL kernel golden tests. Keeps each kernel test focused on
// its math: describe the bindings in order, dispatch, read back the outputs.

let cached: GPUDevice | null = null;

export async function getGpuDevice(): Promise<GPUDevice> {
  if (cached) return cached;
  if (typeof navigator === 'undefined' || !navigator.gpu) throw new Error('no navigator.gpu');
  const adapter =
    (await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' })) ??
    (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
  if (!adapter) throw new Error('no WebGPU adapter');
  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');
  cached = await adapter.requestDevice({ requiredFeatures });
  return cached;
}

export type BindingSpec =
  | { kind: 'uniform'; data: ArrayBufferView }
  | { kind: 'in'; data: ArrayBufferView }
  | { kind: 'out'; length: number }; // f32 output count

export interface RunKernelArgs {
  code: string;
  bindings: BindingSpec[]; // in declared binding order (0..n)
  dispatch: [number, number?, number?];
  entryPoint?: string;
}

/**
 * Create buffers for each binding, run the compute shader, and return the mapped
 * contents of every `out` binding (as Float32Array), keyed by its binding index.
 */
export async function runKernel(
  device: GPUDevice,
  args: RunKernelArgs,
): Promise<Record<number, Float32Array>> {
  const { code, bindings, dispatch } = args;
  const module = device.createShaderModule({ code });
  const pipeline = device.createComputePipeline({
    layout: 'auto',
    compute: { module, entryPoint: args.entryPoint ?? 'main' },
  });

  const buffers: GPUBuffer[] = [];
  const outputs: { index: number; buffer: GPUBuffer; byteLength: number }[] = [];
  const entries: GPUBindGroupEntry[] = [];

  bindings.forEach((b, i) => {
    let buffer: GPUBuffer;
    if (b.kind === 'uniform') {
      buffer = device.createBuffer({
        size: Math.max(16, b.data.byteLength),
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buffer, 0, b.data as ArrayBufferView & BufferSource);
    } else if (b.kind === 'in') {
      buffer = device.createBuffer({
        size: b.data.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      device.queue.writeBuffer(buffer, 0, b.data as ArrayBufferView & BufferSource);
    } else {
      const byteLength = b.length * 4;
      buffer = device.createBuffer({
        size: byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
      });
      outputs.push({ index: i, buffer, byteLength });
    }
    buffers.push(buffer);
    entries.push({ binding: i, resource: { buffer } });
  });

  const bindGroup = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });

  const encoder = device.createCommandEncoder();
  const pass = encoder.beginComputePass();
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, bindGroup);
  pass.dispatchWorkgroups(dispatch[0], dispatch[1] ?? 1, dispatch[2] ?? 1);
  pass.end();

  const readBuffers = outputs.map((o) => {
    const rb = device.createBuffer({
      size: o.byteLength,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    encoder.copyBufferToBuffer(o.buffer, 0, rb, 0, o.byteLength);
    return rb;
  });

  device.queue.submit([encoder.finish()]);

  const result: Record<number, Float32Array> = {};
  for (let k = 0; k < outputs.length; k++) {
    const rb = readBuffers[k]!;
    await rb.mapAsync(GPUMapMode.READ);
    result[outputs[k]!.index] = new Float32Array(rb.getMappedRange().slice(0));
    rb.unmap();
  }
  return result;
}

/** Max absolute difference between two equal-length arrays. */
export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]! - b[i]!));
  return m;
}
