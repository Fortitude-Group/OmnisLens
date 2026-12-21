//! Persistent GPU buffers (T023).
//!
//! Rules from research.md D2:
//! - Everything is allocated once at model load; nothing is created per token.
//! - Each logical activation gets its own buffer. One shared arena would make wgpu insert a barrier
//!   between every pair of dispatches that touch it (gfx-rs/wgpu#2659).
//! - Weight tensors are bound in slices of at most [`MAX_SLICE_BYTES`] so they stay under every
//!   driver's storage binding limit. Slices end on a row boundary so a kernel never needs a row
//!   that straddles two bindings.
//! - The CPU reads back only the sampled token id, through a ring of staging buffers, one token
//!   behind the GPU.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use wgpu::util::DeviceExt;

use crate::{Error, Result};

/// Largest single storage binding we create (1 GiB).
pub const MAX_SLICE_BYTES: u64 = 1 << 30;

/// Storage buffers usable by kernels and as copy sources and destinations.
pub const STORAGE: wgpu::BufferUsages = wgpu::BufferUsages::STORAGE
    .union(wgpu::BufferUsages::COPY_SRC)
    .union(wgpu::BufferUsages::COPY_DST);

/// A weight tensor on the GPU, split into row-aligned slices.
pub struct GpuTensor {
    pub name: String,
    pub slices: Vec<wgpu::Buffer>,
    /// Rows held by each slice (the last slice may hold fewer).
    pub rows_per_slice: u64,
    pub row_bytes: u64,
    pub rows: u64,
}

impl GpuTensor {
    /// Uploads `bytes` (rows × row_bytes, raw GGUF blocks or floats) in row-aligned slices.
    pub fn upload(device: &wgpu::Device, name: &str, bytes: &[u8], row_bytes: u64) -> Result<Self> {
        Self::upload_with(device, name, bytes, row_bytes, None)
    }

    /// [`GpuTensor::upload`], with each slice's rows passed through `pack` on the way (a
    /// same-size layout change such as `plan::repack`). A slice holds whole rows, so `pack.unit`
    /// must divide `row_bytes`.
    pub fn upload_with(
        device: &wgpu::Device,
        name: &str,
        bytes: &[u8],
        row_bytes: u64,
        pack: Option<&Pack>,
    ) -> Result<Self> {
        if row_bytes == 0 || !(bytes.len() as u64).is_multiple_of(row_bytes) {
            return Err(Error::Runtime(format!(
                "{name}: {} bytes is not a whole number of {row_bytes}-byte rows",
                bytes.len()
            )));
        }
        let rows = bytes.len() as u64 / row_bytes;
        let rows_per_slice = (MAX_SLICE_BYTES / row_bytes).max(1);
        let mut slices = Vec::new();
        let mut row = 0;
        while row < rows {
            let n = rows_per_slice.min(rows - row);
            let start = (row * row_bytes) as usize;
            let end = ((row + n) * row_bytes) as usize;
            let label = format!("{name}[{}]", slices.len());
            slices.push(match pack {
                Some(f) => storage_packed(device, &label, &bytes[start..end], f)?,
                None => try_storage_init(device, &label, &bytes[start..end])?,
            });
            row += n;
        }
        Ok(GpuTensor {
            name: name.into(),
            slices,
            rows_per_slice,
            row_bytes,
            rows,
        })
    }
}

/// Creates a storage buffer from bytes, padded to a multiple of 4 as wgpu requires.
pub fn storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> wgpu::Buffer {
    if bytes.len().is_multiple_of(4) {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage: STORAGE,
        })
    } else {
        let mut padded = bytes.to_vec();
        padded.resize(bytes.len().next_multiple_of(4), 0);
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &padded,
            usage: STORAGE,
        })
    }
}

/// [`storage_init`] for weights, where the driver may refuse the allocation: a refused buffer
/// comes back invalid, and mapping it is an error rather than memory to write into. Returns
/// [`Error::OutOfMemory`] (exit 5) naming the buffer instead of panicking in the middle of a load.
pub fn try_storage_init(device: &wgpu::Device, label: &str, bytes: &[u8]) -> Result<wgpu::Buffer> {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len() as u64).max(4).next_multiple_of(4),
        usage: STORAGE,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut().map_err(|_| refused(label))?;
        view.slice(..bytes.len()).copy_from_slice(bytes);
    }
    buf.unmap();
    Ok(buf)
}

/// The driver wouldn't give us `label`. `Session::load` fills in how much the model needs.
fn refused(label: &str) -> Error {
    Error::OutOfMemory {
        needed_mb: 0,
        free_mb: 0,
        hint: format!("the driver refused the buffer {label}"),
    }
}

/// A same-size layout change applied on upload: `f(src, dst)` over chunks whose length is a
/// multiple of `unit` bytes (`plan::repack`'s block pairs).
pub struct Pack<'a> {
    pub f: &'a dyn Fn(&[u8], &mut [u8]),
    pub unit: usize,
}

/// A storage buffer holding the packed `bytes` (same length, padded to a multiple of 4), packed a
/// few MiB at a time into the buffer's mapping, never a whole host copy.
fn storage_packed(device: &wgpu::Device, label: &str, bytes: &[u8], pack: &Pack) -> Result<wgpu::Buffer> {
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (bytes.len() as u64).max(4).next_multiple_of(4),
        usage: STORAGE,
        mapped_at_creation: true,
    });
    {
        let mut view = buf.slice(..).get_mapped_range_mut().map_err(|_| refused(label))?;
        let chunk = ((4 << 20) / pack.unit).max(1) * pack.unit;
        let mut tmp = vec![0u8; chunk.min(bytes.len())];
        for (i, src) in bytes.chunks(chunk).enumerate() {
            let dst = &mut tmp[..src.len()];
            (pack.f)(src, dst);
            view.slice(i * chunk..i * chunk + src.len()).copy_from_slice(dst);
        }
    }
    buf.unmap();
    Ok(buf)
}

/// Creates a zeroed storage buffer of at least `bytes` bytes (minimum 4).
pub fn storage(device: &wgpu::Device, label: &str, bytes: u64) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: bytes.max(4).next_multiple_of(4),
        usage: STORAGE,
        mapped_at_creation: false,
    })
}

/// Uploads f32 data as a storage buffer.
pub fn upload_f32(device: &wgpu::Device, label: &str, data: &[f32]) -> wgpu::Buffer {
    storage_init(device, label, bytemuck::cast_slice(data))
}

/// Uploads u32 data as a storage buffer.
pub fn upload_u32(device: &wgpu::Device, label: &str, data: &[u32]) -> wgpu::Buffer {
    storage_init(device, label, bytemuck::cast_slice(data))
}

/// A small uniform buffer for per-token parameters, written with `queue.write_buffer` before the
/// token's single submit (ordered by the queue, so no extra synchronisation is needed).
pub struct Params {
    pub buffer: wgpu::Buffer,
    pub size: u64,
}

impl Params {
    pub fn new(device: &wgpu::Device, label: &str, size: u64) -> Self {
        let size = size.max(16).next_multiple_of(16);
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Params { buffer, size }
    }

    pub fn write<T: bytemuck::Pod>(&self, queue: &wgpu::Queue, value: &T) {
        queue.write_buffer(&self.buffer, 0, bytemuck::bytes_of(value));
    }
}

/// One staging slot of the readback ring.
struct Slot {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    pending: bool,
}

/// Ring of mappable staging buffers for reading small results (the token id) without stalling.
///
/// Usage per token: [`ReadbackRing::encode_copy`] into the token's command encoder, submit, then
/// [`ReadbackRing::request`]. Later, [`ReadbackRing::try_take`] returns the bytes once mapped.
pub struct ReadbackRing {
    slots: Vec<Slot>,
    bytes: u64,
    next: usize,
}

impl ReadbackRing {
    pub fn new(device: &wgpu::Device, slots: usize, bytes: u64) -> Self {
        let bytes = bytes.max(4).next_multiple_of(4);
        let slots = (0..slots.max(1))
            .map(|i| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("readback[{i}]")),
                    size: bytes,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                ready: Arc::new(AtomicBool::new(false)),
                pending: false,
            })
            .collect();
        ReadbackRing {
            slots,
            bytes,
            next: 0,
        }
    }

    /// Records a copy of `src` into the next free slot and returns that slot's index.
    pub fn encode_copy(&mut self, enc: &mut wgpu::CommandEncoder, src: &wgpu::Buffer) -> Result<usize> {
        let i = self.next;
        if self.slots[i].pending {
            return Err(Error::Runtime(
                "readback ring is full: take results before reusing a slot".into(),
            ));
        }
        enc.copy_buffer_to_buffer(src, 0, &self.slots[i].buffer, 0, self.bytes);
        self.next = (i + 1) % self.slots.len();
        Ok(i)
    }

    /// Starts mapping a slot after the submit that copied into it.
    pub fn request(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        s.pending = true;
        s.ready.store(false, Ordering::Release);
        let ready = s.ready.clone();
        s.buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                ready.store(true, Ordering::Release);
            }
        });
    }

    /// Releases every slot still waiting to be taken. A request that failed part way (a GPU
    /// timeout, a device error) leaves its slots pending, and without this the next request
    /// fails with "readback ring is full". Only call it between requests.
    pub fn drain(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::Poll);
        for s in &mut self.slots {
            if s.pending {
                // Unmapping also cancels a map that hasn't completed.
                s.buffer.unmap();
                s.pending = false;
                s.ready.store(false, Ordering::Release);
            }
        }
        self.next = 0;
    }

    /// Returns the slot's bytes if its map has completed; call `device.poll` to make progress.
    pub fn try_take(&mut self, slot: usize) -> Option<Vec<u8>> {
        let s = &mut self.slots[slot];
        if !s.pending || !s.ready.load(Ordering::Acquire) {
            return None;
        }
        let data = s.buffer.slice(..).get_mapped_range().expect("mapped").to_vec();
        s.buffer.unmap();
        s.pending = false;
        Some(data)
    }
}

/// Longest any blocking GPU wait may take before it is reported as a timeout (Constitution XIII).
pub const GPU_WAIT_LIMIT: std::time::Duration = std::time::Duration::from_secs(60);

/// Blocks until the GPU finishes the latest submission, or fails after [`GPU_WAIT_LIMIT`].
/// Never use an unbounded wait: a stuck driver must surface as an error, not a hang.
#[cfg(not(target_arch = "wasm32"))]
pub fn wait_bounded(device: &wgpu::Device) -> Result<()> {
    device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: Some(GPU_WAIT_LIMIT),
        })
        .map(|_| ())
        .map_err(|e| match e {
            wgpu::PollError::Timeout => Error::Timeout {
                what: "waiting for the GPU".into(),
                seconds: GPU_WAIT_LIMIT.as_secs(),
            },
            other => Error::Runtime(format!("GPU wait failed: {other}")),
        })
}

/// On the web nothing can block: the browser orders submissions on the queue, and readbacks
/// complete through [`ReadbackRing::try_take`] once the page yields to its event loop.
#[cfg(target_arch = "wasm32")]
pub fn wait_bounded(_device: &wgpu::Device) -> Result<()> {
    Ok(())
}

/// Copies a buffer back and blocks until it's readable. For tests and one-off reads, never per token.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_bytes_blocking(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<u8> {
    let size = src.size();
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("read_bytes_blocking"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(src, 0, &staging, 0, size);
    queue.submit([enc.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    wait_bounded(device).expect("GPU readback");
    let out = staging.slice(..).get_mapped_range().expect("mapped").to_vec();
    staging.unmap();
    out
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_f32_blocking(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<f32> {
    bytemuck::pod_collect_to_vec(&read_bytes_blocking(device, queue, src))
}

#[cfg(not(target_arch = "wasm32"))]
pub fn read_u32_blocking(device: &wgpu::Device, queue: &wgpu::Queue, src: &wgpu::Buffer) -> Vec<u32> {
    bytemuck::pod_collect_to_vec(&read_bytes_blocking(device, queue, src))
}

/// Records one compute dispatch with a bind group built from `buffers` (binding i = buffers[i]).
/// Tests and simple tools use this; the decode plan builds its bind groups once instead.
pub fn dispatch_once(
    device: &wgpu::Device,
    enc: &mut wgpu::CommandEncoder,
    kernel: &crate::kernels::Kernel,
    buffers: &[&wgpu::Buffer],
    workgroups: [u32; 3],
) {
    let entries: Vec<wgpu::BindGroupEntry> = buffers
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &kernel.layout,
        entries: &entries,
    });
    let mut pass = enc.begin_compute_pass(&Default::default());
    pass.set_pipeline(&kernel.pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups(workgroups[0], workgroups[1], workgroups[2]);
}
