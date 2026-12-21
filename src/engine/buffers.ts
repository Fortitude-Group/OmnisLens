// GPU buffer helpers + limit checks (task T011). Used by the loader and the engine.

import { EngineError } from './types.js';

export function storageBuffer(
  device: GPUDevice,
  data: ArrayBufferView,
  extraUsage: GPUBufferUsageFlags = 0,
): GPUBuffer {
  const buf = device.createBuffer({
    size: Math.max(4, data.byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
  });
  device.queue.writeBuffer(buf, 0, data as ArrayBufferView & BufferSource);
  return buf;
}

export function emptyStorage(
  device: GPUDevice,
  byteLength: number,
  extraUsage: GPUBufferUsageFlags = 0,
): GPUBuffer {
  return device.createBuffer({
    size: Math.max(4, byteLength),
    usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | extraUsage,
  });
}

export function uniformBuffer(device: GPUDevice, data: ArrayBufferView): GPUBuffer {
  const buf = device.createBuffer({
    size: Math.max(16, data.byteLength),
    usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
  });
  device.queue.writeBuffer(buf, 0, data as ArrayBufferView & BufferSource);
  return buf;
}

/** Fail loudly (typed) if a single binding would exceed the device's limit. */
export function checkBindingSize(byteLength: number, maxBindingSize: number, what: string): void {
  if (byteLength > maxBindingSize) {
    throw new EngineError(
      'LIMIT_EXCEEDED',
      `${what} needs a ${byteLength}-byte binding but the device allows ${maxBindingSize}`,
      { what, needed: byteLength, have: maxBindingSize },
    );
  }
}

/** Copy `count` f32 values back to the CPU, starting at `offset` f32s into the buffer. */
export async function readbackF32(
  device: GPUDevice,
  src: GPUBuffer,
  count: number,
  offset = 0,
): Promise<Float32Array> {
  const byteLength = count * 4;
  const staging = device.createBuffer({
    size: byteLength,
    usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
  });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(src, offset * 4, staging, 0, byteLength);
  device.queue.submit([enc.finish()]);
  await staging.mapAsync(GPUMapMode.READ);
  const out = new Float32Array(staging.getMappedRange().slice(0));
  staging.unmap();
  staging.destroy();
  return out;
}
