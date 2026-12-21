//! The linear-memory trace (T058, research D7): six f16 signals per Gated DeltaNet value head.
//!
//! Sources, per value head h of one decode token:
//! - `gated_delta_net.wgsl` under TRACE writes a 16-float record at `trace[h * 16]`:
//!   `[0]` decay e^g, `[1]` write strength beta, then per state column tile c (0..4):
//!   `[2 + c]` sum of surprise^2, `[6 + c]` sum of u^2, `[10 + c]` sum of S^2, `[14..16]` zero.
//! - `attention_topk.wgsl` entry `gate_mean_only` on the z projection gives the out gate:
//!   mean over the head's d_v channels of sigmoid(z). The layer multiplies by silu(z) = z sigmoid(z);
//!   the sigmoid part is the bounded "how open is the gate" signal, the same measure as the
//!   full-attention gate, so the two read alike in the visualiser.
//!
//! Packed order per head (contracts/internals-stream.md section 3):
//! `decay, write, surprise, write_norm, state_norm, out_gate`, where surprise = |v - S'^T k|,
//! write_norm = |u| = beta |v - S'^T k| and state_norm = |S|_F after the update.

use half::f16;

use crate::{Error, Result};

/// Floats per value head in the gated_delta_net TRACE record.
pub const GDN_RECORD: usize = 16;
/// f16 signals per value head in the memory section.
pub const SIGNALS: usize = 6;

/// One value head's memory signals for one token.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemorySignals {
    /// e^g in (0, 1]: how much of the memory survives this token.
    pub decay: f32,
    /// beta in (0, 1): how strongly this token writes.
    pub write: f32,
    /// |v - S'^T k|: how wrong the memory's recall for this key was.
    pub surprise: f32,
    /// |u|: the size of the correction written.
    pub write_norm: f32,
    /// |S|_F after the write.
    pub state_norm: f32,
    /// Mean sigmoid of the output gate z.
    pub out_gate: f32,
}

impl MemorySignals {
    /// Reads one head's 16-float GDN TRACE record plus its out-gate mean.
    pub fn from_record(rec: &[f32], out_gate: f32) -> Self {
        let tiles = |at: usize| rec[at..at + 4].iter().sum::<f32>().sqrt();
        MemorySignals {
            decay: rec[0],
            write: rec[1],
            surprise: tiles(2),
            write_norm: tiles(6),
            state_norm: tiles(10),
            out_gate,
        }
    }

    pub fn to_array(self) -> [f32; SIGNALS] {
        [
            self.decay,
            self.write,
            self.surprise,
            self.write_norm,
            self.state_norm,
            self.out_gate,
        ]
    }
}

/// Packs one linear layer: `gdn_trace` is `n_v_heads * 16` floats, `out_gate` one per head.
/// Returns `n_v_heads * 6` f16 in section order.
pub fn pack(gdn_trace: &[f32], out_gate: &[f32]) -> Result<Vec<f16>> {
    let heads = out_gate.len();
    if gdn_trace.len() < heads * GDN_RECORD {
        return Err(Error::Runtime(format!(
            "memory trace: {} floats for {heads} heads, need {}",
            gdn_trace.len(),
            heads * GDN_RECORD
        )));
    }
    Ok(gdn_trace
        .chunks_exact(GDN_RECORD)
        .zip(out_gate)
        .flat_map(|(rec, &g)| MemorySignals::from_record(rec, g).to_array())
        .map(f16::from_f32)
        .collect())
}

/// The inverse of [`pack`] (for tests and the frame decoder).
pub fn unpack(packed: &[f16]) -> Vec<MemorySignals> {
    packed
        .chunks_exact(SIGNALS)
        .map(|s| MemorySignals {
            decay: s[0].to_f32(),
            write: s[1].to_f32(),
            surprise: s[2].to_f32(),
            write_norm: s[3].to_f32(),
            state_norm: s[4].to_f32(),
            out_gate: s[5].to_f32(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packs_tile_sums_as_norms() {
        let mut rec = [0f32; GDN_RECORD];
        rec[0] = 0.9;
        rec[1] = 0.25;
        rec[2..6].copy_from_slice(&[1.0, 2.0, 3.0, 3.0]); // |.| = 3
        rec[6..10].copy_from_slice(&[4.0, 0.0, 0.0, 0.0]); // 2
        rec[10..14].copy_from_slice(&[16.0, 0.0, 0.0, 9.0]); // 5
        let p = pack(&rec, &[0.5]).unwrap();
        assert_eq!(p.len(), SIGNALS);
        let s = unpack(&p)[0];
        assert_eq!(
            s.to_array(),
            [f16::from_f32(0.9).to_f32(), 0.25, 3.0, 2.0, 5.0, 0.5]
        );
    }

    #[test]
    fn short_input_is_an_error() {
        assert!(pack(&[0.0; 16], &[0.5, 0.5]).is_err());
    }
}
