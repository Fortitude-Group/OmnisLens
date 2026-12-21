//! Building the internals stream's `OILT` token frames from what the engine produced.

use std::time::Instant;

use omnis_lens_core::trace::ring::TokenTrace as CoreTrace;
use omnis_lens_server::internals_ws::frame::{
    ATTN_TOPK, EMPTY_POS, LENS_IDS, MEMORY_VALUES, Section, TokenTrace,
};

/// A token frame carrying only the token's text (used when the GPU trace is off or absent).
pub fn text_only(request_id: &str, index: u32, token_id: u32, t0: Instant, text: &str) -> TokenTrace {
    TokenTrace {
        request_id: request_id.to_string(),
        index,
        token_id,
        t_ms: t0.elapsed().as_secs_f32() * 1000.0,
        sections: vec![Section::Text(text.to_string())],
    }
}

/// The frame for one traced token (contracts/internals-stream.md).
pub fn from_core(request_id: &str, t: &CoreTrace) -> TokenTrace {
    let mut sections = Vec::new();
    for a in &t.attention {
        let heads = a
            .topk
            .chunks(ATTN_TOPK)
            .map(|h| {
                h.iter()
                    .filter(|(p, _)| *p != EMPTY_POS)
                    .map(|(p, w)| (*p, w.to_f32()))
                    .collect()
            })
            .collect();
        sections.push(Section::AttnTopk {
            layer: a.layer as u16,
            heads,
        });
        if let Some(g) = &a.gate {
            sections.push(Section::AttnGate {
                layer: a.layer as u16,
                gates: g.iter().map(|x| x.to_f32()).collect(),
            });
        }
    }
    for m in &t.memory {
        let heads = m
            .signals
            .chunks_exact(MEMORY_VALUES)
            .map(|c| std::array::from_fn(|i| c[i].to_f32()))
            .collect();
        sections.push(Section::Memory {
            layer: m.layer as u16,
            heads,
        });
    }
    if let Some(l) = &t.lens
        && l.ids.len() == LENS_IDS
    {
        let ids = std::array::from_fn(|i| l.ids[i]);
        let layers = l
            .logits
            .chunks_exact(LENS_IDS)
            .map(|c| std::array::from_fn(|i| c[i].to_f32()))
            .collect();
        sections.push(Section::Lens { ids, layers });
    }
    if !t.final_topk.is_empty() {
        let entries = std::array::from_fn(|i| t.final_topk.get(i).copied().unwrap_or((u32::MAX, 0.0)));
        sections.push(Section::FinalTopk { entries });
    }
    sections.push(Section::Text(t.text.clone()));
    TokenTrace {
        request_id: request_id.to_string(),
        index: t.index,
        token_id: t.token_id,
        t_ms: t.t_ms,
        sections,
    }
}

#[cfg(test)]
mod tests {
    use half::f16;
    use omnis_lens_core::trace::ring::{LayerAttention, LayerMemory, Lens};
    use omnis_lens_server::internals_ws::frame::decode;

    use super::*;

    #[test]
    fn text_frame_round_trips() {
        let f = text_only("req-1", 3, 42, Instant::now(), "hi");
        let d = decode(&f.encode()).unwrap();
        assert_eq!((d.index, d.token_id), (3, 42));
    }

    #[test]
    fn core_trace_becomes_every_section() {
        let mut topk = vec![(EMPTY_POS, f16::ZERO); 2 * ATTN_TOPK];
        topk[0] = (5, f16::from_f32(0.75));
        let t = CoreTrace {
            request: 1,
            index: 2,
            token_id: 9,
            t_ms: 1.0,
            attention: vec![LayerAttention {
                layer: 3,
                topk,
                gate: Some(vec![f16::ONE; 2]),
            }],
            memory: vec![LayerMemory {
                layer: 0,
                signals: vec![f16::from_f32(0.5); 12],
            }],
            lens: Some(Lens {
                ids: (0..16).collect(),
                logits: vec![f16::ONE; 2 * 16],
            }),
            final_topk: vec![(9, 0.9), (4, 0.1)],
            text: "x".into(),
        };
        let f = from_core("req-1", &t);
        let d = decode(&f.encode()).unwrap();
        assert_eq!(d.sections.len(), 6);
        match &d.sections[0] {
            Section::AttnTopk { layer, heads } => {
                assert_eq!((*layer, heads.len()), (3, 2));
                assert_eq!(heads[0][0], (5, 0.75));
            }
            s => panic!("{s:?}"),
        }
        assert!(matches!(&d.sections[2], Section::Memory { heads, .. } if heads.len() == 2));
        match &d.sections[4] {
            Section::FinalTopk { entries } => {
                assert_eq!(entries[0].0, 9);
                assert!((entries[0].1 - 0.9).abs() < 1e-3);
            }
            s => panic!("{s:?}"),
        }
    }
}
