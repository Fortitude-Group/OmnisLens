//! Per-token trace readback: the trace buffers copied one after another into one staging slot
//! after the token's compute pass, mapped a token later (like the token-id ring), and split into
//! sections at their offsets.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use half::f16;

use super::LENS_K;
use super::lens::{NO_ID, parse_topk};
use super::memory;
use super::ring::{LayerAttention, LayerMemory, Lens, TokenTrace};
use crate::{Error, Result};

/// What one section of the readback holds.
pub(crate) enum Part {
    Residuals,
    FinalTopk,
    Lens,
    AttnTopk(u32),
    AttnGate(u32),
    Gdn(u32),
    ZGate(u32),
}

struct Slot {
    buffer: wgpu::Buffer,
    ready: Arc<AtomicBool>,
    pending: bool,
}

/// One token's internals as read back, before the host adds the token's id, time and text.
#[derive(Debug, Clone, PartialEq)]
pub struct TokenSections {
    /// `n_layers * hidden` f32, layer-major (for the on-demand lens).
    pub residuals: Vec<f32>,
    pub final_topk: Vec<(u32, f32)>,
    pub lens: Lens,
    pub attention: Vec<LayerAttention>,
    pub memory: Vec<LayerMemory>,
}

impl TokenSections {
    /// Splits into the ring's [`TokenTrace`] and the residuals stored beside it.
    pub fn into_trace(
        self,
        request: u64,
        index: u32,
        token_id: u32,
        t_ms: f32,
        text: String,
    ) -> (TokenTrace, Vec<f32>) {
        let t = TokenTrace {
            request,
            index,
            token_id,
            t_ms,
            attention: self.attention,
            memory: self.memory,
            lens: Some(self.lens),
            final_topk: self.final_topk,
            text,
        };
        (t, self.residuals)
    }
}

pub(crate) struct Readback {
    /// (source, bytes from its start), copied back to back into the slot.
    copies: Vec<(wgpu::Buffer, u64)>,
    /// (what, byte offset in the slot, bytes), in parse order.
    parts: Vec<(Part, u64, u64)>,
    total: u64,
    n_layers: u32,
    slots: Vec<Slot>,
    next: usize,
}

impl Readback {
    /// `copies` are (source, bytes to copy from its start), laid out back to back in a slot;
    /// `parts` are (what, offset in that layout, bytes), in parse order (a layer's attention top-k
    /// before its gate, its delta-net record before its z gate).
    pub fn new(
        device: &wgpu::Device,
        copies: Vec<(wgpu::Buffer, u64)>,
        parts: Vec<(Part, u64, u64)>,
        n_layers: u32,
        slots: usize,
    ) -> Self {
        let total: u64 = copies.iter().map(|c| c.1).sum();
        debug_assert!(
            parts.iter().all(|p| p.1 + p.2 <= total),
            "trace part past the slot"
        );
        let slots = (0..slots.max(1))
            .map(|i| Slot {
                buffer: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("trace staging[{i}]")),
                    size: total,
                    usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                ready: Arc::new(AtomicBool::new(false)),
                pending: false,
            })
            .collect();
        Readback {
            copies,
            parts,
            total,
            n_layers,
            slots,
            next: 0,
        }
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    pub fn encode(&mut self, enc: &mut wgpu::CommandEncoder) -> Result<usize> {
        let i = self.next;
        if self.slots[i].pending {
            return Err(Error::Runtime(
                "trace readback ring is full: take results first".into(),
            ));
        }
        let mut off = 0;
        for (src, size) in &self.copies {
            enc.copy_buffer_to_buffer(src, 0, &self.slots[i].buffer, off, *size);
            off += size;
        }
        self.next = (i + 1) % self.slots.len();
        Ok(i)
    }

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

    /// Releases every slot still waiting to be taken, so the next request starts on an empty
    /// ring. A token whose map hadn't completed when it was collected, or one submitted past the
    /// end of a reply, leaves its slot pending, and without this the next traced request fails
    /// with "trace readback ring is full" after its first token. Only call it between requests.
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

    pub fn try_take(&mut self, slot: usize) -> Option<Result<TokenSections>> {
        let s = &mut self.slots[slot];
        if !s.pending || !s.ready.load(Ordering::Acquire) {
            return None;
        }
        let bytes = match s.buffer.slice(..).get_mapped_range() {
            Ok(v) => v.to_vec(),
            Err(e) => return Some(Err(Error::Runtime(format!("trace readback: {e}")))),
        };
        s.buffer.unmap();
        s.pending = false;
        Some(self.parse(&bytes))
    }

    pub fn parse(&self, bytes: &[u8]) -> Result<TokenSections> {
        if bytes.len() as u64 != self.total {
            return Err(Error::Runtime(format!(
                "trace readback of {} bytes, expected {}",
                bytes.len(),
                self.total
            )));
        }
        let f32s = |b: &[u8]| -> Vec<f32> { bytemuck::pod_collect_to_vec(b) };
        let mut out = TokenSections {
            residuals: vec![],
            final_topk: vec![],
            lens: Lens {
                ids: vec![],
                logits: vec![],
            },
            attention: vec![],
            memory: vec![],
        };
        let mut raw_lens = Vec::new();
        let mut raw_final: &[u8] = &[];
        let mut gdn_raw: Vec<(u32, Vec<f32>)> = Vec::new();
        for (part, off, size) in &self.parts {
            let b = &bytes[*off as usize..(*off + *size) as usize];
            match part {
                Part::Residuals => out.residuals = f32s(b),
                Part::FinalTopk => raw_final = b,
                Part::Lens => raw_lens = f32s(b),
                Part::AttnTopk(l) => out.attention.push(LayerAttention {
                    layer: *l,
                    topk: b
                        .chunks_exact(8)
                        .map(|c| {
                            let pos = u32::from_le_bytes(c[0..4].try_into().unwrap());
                            (
                                pos,
                                f16::from_f32(f32::from_le_bytes(c[4..8].try_into().unwrap())),
                            )
                        })
                        .collect(),
                    gate: None,
                }),
                Part::AttnGate(l) => {
                    if let Some(a) = out.attention.iter_mut().find(|a| a.layer == *l) {
                        a.gate = Some(f32s(b).into_iter().map(f16::from_f32).collect());
                    }
                }
                Part::Gdn(l) => gdn_raw.push((*l, f32s(b))),
                Part::ZGate(l) => {
                    let rec = gdn_raw
                        .iter()
                        .find(|(g, _)| g == l)
                        .map(|(_, r)| r.as_slice())
                        .unwrap_or(&[]);
                    out.memory.push(LayerMemory {
                        layer: *l,
                        signals: memory::pack(rec, &f32s(b))?,
                    });
                }
            }
        }
        out.final_topk = parse_topk(raw_final);
        // Lens columns whose id slot is empty (vocab < 16) are dropped, never sent as zeros.
        let ids: Vec<u32> = raw_final
            .chunks_exact(8)
            .map(|c| u32::from_le_bytes(c[0..4].try_into().unwrap()))
            .collect();
        let keep: Vec<usize> = (0..ids.len()).filter(|&i| ids[i] != NO_ID).collect();
        out.lens.ids = keep.iter().map(|&i| ids[i]).collect();
        for l in 0..self.n_layers as usize {
            for &i in &keep {
                out.lens
                    .logits
                    .push(f16::from_f32(raw_lens[l * LENS_K as usize + i]));
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod drain_tests {
    use super::*;
    use crate::device::{AdapterChoice, open_blocking};

    /// A slot left pending (its token was never taken) blocks the ring until it is drained.
    #[test]
    fn a_slot_left_pending_is_freed_by_drain() {
        let Ok(gpu) = open_blocking(&AdapterChoice::default()) else {
            eprintln!("SKIP: no GPU");
            return;
        };
        let src = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("src"),
            size: 64,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let mut rb = Readback::new(&gpu.device, vec![(src, 64)], vec![(Part::Residuals, 0, 64)], 1, 2);
        for _ in 0..2 {
            let mut enc = gpu.device.create_command_encoder(&Default::default());
            let slot = rb.encode(&mut enc).expect("a free slot");
            gpu.queue.submit([enc.finish()]);
            rb.request(slot);
        }
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        assert!(
            rb.encode(&mut enc).is_err(),
            "both slots pending: the ring is full"
        );
        rb.drain(&gpu.device);
        let mut enc = gpu.device.create_command_encoder(&Default::default());
        assert_eq!(
            rb.encode(&mut enc).expect("drained"),
            0,
            "drain starts the ring over"
        );
    }
}
