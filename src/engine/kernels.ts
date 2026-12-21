// Compute-pipeline manager: compiles every kernel once and records dispatches.
// Each dependent dispatch goes in its own compute pass so WebGPU's automatic
// cross-pass barriers guarantee write→read visibility (correctness-first).

import rmsnorm from '../kernels/rmsnorm.wgsl?raw';
import rope from '../kernels/rope.wgsl?raw';
import softmax from '../kernels/softmax.wgsl?raw';
import swiglu from '../kernels/swiglu.wgsl?raw';
import sampling from '../kernels/sampling.wgsl?raw';
import matmulQ4 from '../kernels/matmul_q4.wgsl?raw';
import matmulGemv from '../kernels/matmul_gemv.wgsl?raw';
import attention from '../kernels/attention.wgsl?raw';
import attentionWeights from '../kernels/attention_weights.wgsl?raw';
import embedGather from '../kernels/embed_gather.wgsl?raw';
import residualAdd from '../kernels/residual_add.wgsl?raw';

export const KERNEL_SOURCES: Record<string, string> = {
  rmsnorm,
  rope,
  softmax,
  swiglu,
  sampling,
  matmul_q4: matmulQ4,
  matmul_gemv: matmulGemv,
  attention,
  attention_weights: attentionWeights,
  embed_gather: embedGather,
  residual_add: residualAdd,
};

export type KernelName = keyof typeof KERNEL_SOURCES;

export class Kernels {
  private readonly pipelines = new Map<string, GPUComputePipeline>();

  constructor(private readonly device: GPUDevice) {
    for (const [name, code] of Object.entries(KERNEL_SOURCES)) {
      const module = device.createShaderModule({ code, label: name });
      this.pipelines.set(
        name,
        device.createComputePipeline({
          layout: 'auto',
          compute: { module, entryPoint: 'main' },
          label: name,
        }),
      );
    }
  }

  /** Record one kernel dispatch as its own compute pass. */
  dispatch(
    encoder: GPUCommandEncoder,
    name: KernelName,
    buffers: GPUBuffer[],
    workgroups: [number, number?, number?],
  ): void {
    const pipeline = this.pipelines.get(name);
    if (!pipeline) throw new Error(`unknown kernel ${name}`);
    const bindGroup = this.device.createBindGroup({
      layout: pipeline.getBindGroupLayout(0),
      entries: buffers.map((buffer, binding) => ({ binding, resource: { buffer } })),
    });
    const pass = encoder.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, bindGroup);
    pass.dispatchWorkgroups(workgroups[0], workgroups[1] ?? 1, workgroups[2] ?? 1);
    pass.end();
  }
}
