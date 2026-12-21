// The internals stream, as the server speaks it (specs/002-glass-box-engine/contracts/
// internals-stream.md, protocol 1.0.0). Field names are the wire names on purpose.

export const PROTOCOL_VERSION = '1.0.0';
export const PROTOCOL_MAJOR = 1;

export interface ModelInfo {
  id: string;
  arch: string;
  n_layers: number;
  layer_kinds: string[];
  n_heads: number;
  n_kv_heads: number;
  n_v_heads: number;
  hidden: number;
  vocab: number;
}

export interface SteeringControl {
  id: string;
  name: string;
  description: string;
  layer: number;
  range: [number, number];
  strength: number;
}

export interface ControlState {
  id: string;
  strength: number;
}

export interface ContextToken {
  id: number;
  text: string;
  special: boolean;
}

export type RequestSource = 'api' | 'terminal' | 'visualiser' | 'lmstudio';
export type FinishReason = 'stop' | 'length' | 'cancelled' | 'context_full';

export interface TopToken {
  id: number;
  text: string;
  prob: number;
}

export type ServerMessage =
  | {
      type: 'hello';
      protocol: string;
      model: ModelInfo;
      device: { name: string; backend: string };
      steering_controls: SteeringControl[];
    }
  | {
      type: 'request_start';
      request_id: string;
      source: RequestSource;
      context_tokens: ContextToken[];
      prompt_len: number;
    }
  | { type: 'prefill_attention'; request_id: string; layer: number; head: 'mean' | number }
  | {
      type: 'request_end';
      request_id: string;
      finish_reason: FinishReason;
      tokens: number;
      ttft_ms: number;
      tok_per_s: number;
    }
  | { type: 'lens_full'; request_id: string; index: number; layer: number; top: TopToken[] }
  | { type: 'steering_state'; controls: ControlState[] }
  | {
      type: 'ablation_result';
      request_id: string;
      base_logp: number;
      tokens: { index: number; drop: number }[];
    }
  | { type: 'frames_dropped'; count: number }
  | { type: 'error'; code: string; message: string; request_id?: string; index?: number };

export type ClientMessage =
  | { type: 'subscribe'; attention_layers: number[]; full_rows: boolean }
  | ({ type: 'chat' } & Record<string, unknown>)
  | { type: 'steer'; id: string; strength: number }
  | { type: 'lens_request'; request_id: string; index: number; layer: number }
  | { type: 'ablate'; request_id: string; token_indexes: number[] };

// ---- binary TokenTrace frames

export interface AttnTopkSection {
  kind: 'attn_topk';
  layer: number;
  /** Per head, strongest first. */
  heads: { pos: number; w: number }[][];
}
export interface AttnGateSection {
  kind: 'attn_gate';
  layer: number;
  gates: number[];
}
export interface MemoryHead {
  decay: number;
  write: number;
  surprise: number;
  write_norm: number;
  state_norm: number;
  out_gate: number;
}
export interface MemorySection {
  kind: 'memory';
  layer: number;
  heads: MemoryHead[];
}
export interface LensSection {
  kind: 'lens';
  /** The final top-16 token ids. */
  ids: number[];
  /** For each layer, the logit of each of those 16 ids. */
  layers: number[][];
}
export interface FinalTopkSection {
  kind: 'final_topk';
  entries: { id: number; prob: number }[];
}
export interface TextSection {
  kind: 'text';
  text: string;
}
export type TraceSection =
  | AttnTopkSection
  | AttnGateSection
  | MemorySection
  | LensSection
  | FinalTopkSection
  | TextSection;

export interface TraceFrame {
  major: number;
  flags: number;
  /** FNV-1a 64 of the request id, 16 hex digits. */
  request_hash: string;
  index: number;
  token_id: number;
  t_ms: number;
  sections: TraceSection[];
}
