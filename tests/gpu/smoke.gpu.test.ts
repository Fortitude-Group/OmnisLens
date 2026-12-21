import { describe, it, expect } from 'vitest';

// Harness smoke test: prove WebGPU compute works in the headless browser runner by
// running a trivial "multiply by 2" compute shader end to end (adapter → device →
// pipeline → dispatch → readback). If this passes, the kernel golden-test loop works.

describe('WebGPU harness', () => {
  it('has a working navigator.gpu adapter', async () => {
    expect(navigator.gpu, 'navigator.gpu missing').toBeDefined();
    const adapter =
      (await navigator.gpu.requestAdapter()) ??
      (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
    console.log('[gpu] adapter:', adapter ? JSON.stringify(adapter.info ?? {}) : 'NONE');
    expect(adapter, 'no WebGPU adapter (hardware or fallback) in the test browser').not.toBeNull();
  });

  it('runs a trivial compute shader (x2) and reads results back', async () => {
    const adapter =
      (await navigator.gpu.requestAdapter()) ??
      (await navigator.gpu.requestAdapter({ forceFallbackAdapter: true }));
    if (!adapter) throw new Error('no adapter (hardware or fallback)');
    const device = await adapter.requestDevice();

    const input = new Float32Array([1, 2, 3, 4, 5, 6, 7, 8]);
    const byteSize = input.byteLength;

    const inBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    device.queue.writeBuffer(inBuf, 0, input);

    const outBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC,
    });

    const module = device.createShaderModule({
      code: /* wgsl */ `
        @group(0) @binding(0) var<storage, read> src: array<f32>;
        @group(0) @binding(1) var<storage, read_write> dst: array<f32>;
        @compute @workgroup_size(64)
        fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
          let i = gid.x;
          if (i < arrayLength(&src)) { dst[i] = src[i] * 2.0; }
        }
      `,
    });

    const pipeline = device.createComputePipeline({
      layout: 'auto',
      compute: { module, entryPoint: 'main' },
    });

    const bindGroup = device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: inBuf } },
        { binding: 1, resource: { buffer: outBuf } },
      ],
    });

    const encoder = device.createCommandEncoder();
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(Math.ceil(input.length / 64));
    pass.end();

    const readBuf = device.createBuffer({
      size: byteSize,
      usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
    });
    encoder.copyBufferToBuffer(outBuf, 0, readBuf, 0, byteSize);
    device.queue.submit([encoder.finish()]);

    await readBuf.mapAsync(GPUMapMode.READ);
    const result = new Float32Array(readBuf.getMappedRange().slice(0));
    readBuf.unmap();

    expect(Array.from(result)).toEqual([2, 4, 6, 8, 10, 12, 14, 16]);
    device.destroy();
  });
});
