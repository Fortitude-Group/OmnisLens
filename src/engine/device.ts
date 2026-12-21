// WebGPU device acquisition + capability reporting (task T010).
// probeCapabilities() never throws for "no WebGPU" — it returns hasWebGPU:false so
// the UI can reach the recorded-demo fallback (FR-012).

import type { CapabilityReport } from './types.js';

const REQUIRED_LIMIT_KEYS = [
  'maxComputeWorkgroupStorageSize',
  'maxComputeInvocationsPerWorkgroup',
  'maxComputeWorkgroupSizeX',
  'maxStorageBufferBindingSize',
  'maxBufferSize',
  'maxComputeWorkgroupsPerDimension',
] as const;

async function requestAnyAdapter(): Promise<GPUAdapter | null> {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const hw = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  if (hw) return hw;
  // Software fallback (SwiftShader) — correctness over speed.
  return navigator.gpu.requestAdapter({ forceFallbackAdapter: true });
}

function readLimits(limits: GPUSupportedLimits): NonNullable<CapabilityReport['limits']> {
  const out = {} as NonNullable<CapabilityReport['limits']>;
  for (const k of REQUIRED_LIMIT_KEYS) {
    out[k] = limits[k] as number;
  }
  return out;
}

/** Pick kernel variants from the device's limits/features (research R4). */
export function selectVariants(
  limits: NonNullable<CapabilityReport['limits']>,
  features: NonNullable<CapabilityReport['features']>,
): NonNullable<CapabilityReport['selectedVariants']> {
  // A register-blocked 32×32 matmul (8 KiB shared, 64 threads) fits the guaranteed
  // floor, so it is used whenever the limits confirm it; otherwise the 16×16 baseline.
  const matmul: 'baseline16' | 'regblock32' =
    limits.maxComputeWorkgroupStorageSize >= 8192 && limits.maxComputeInvocationsPerWorkgroup >= 64
      ? 'regblock32'
      : 'baseline16';
  const reduction: 'workgroup' | 'subgroup' = features.subgroups ? 'subgroup' : 'workgroup';
  return { matmul, reduction };
}

/** Inspect the machine without committing to a device. Safe on any browser. */
export async function probeCapabilities(): Promise<CapabilityReport> {
  const adapter = await requestAnyAdapter();
  if (!adapter) return { hasWebGPU: false };

  const info = adapter.info as GPUAdapterInfo | undefined;
  const features = {
    subgroups: adapter.features.has('subgroups'),
    shaderF16: adapter.features.has('shader-f16'),
  };
  const limits = readLimits(adapter.limits);
  return {
    hasWebGPU: true,
    adapterInfo: {
      vendor: info?.vendor ?? '',
      architecture: info?.architecture ?? '',
      device: info?.device ?? '',
      description: info?.description ?? '',
    },
    limits,
    features,
    selectedVariants: selectVariants(limits, features),
  };
}

export interface AcquiredDevice {
  device: GPUDevice;
  report: CapabilityReport;
}

/**
 * Acquire a GPUDevice, opting into shader-f16 when available (f32 accumulation is
 * always used regardless — research R4). Throws if WebGPU is unavailable.
 */
export async function acquireDevice(): Promise<AcquiredDevice> {
  const adapter = await requestAnyAdapter();
  if (!adapter) throw new Error('WebGPU unavailable: no adapter');

  const requiredFeatures: GPUFeatureName[] = [];
  if (adapter.features.has('shader-f16')) requiredFeatures.push('shader-f16');

  const device = await adapter.requestDevice({ requiredFeatures });
  const report = await probeCapabilities();
  return { device, report };
}
