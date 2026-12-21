# M4: Qwen3.8-27B (T014)

Measured 2026-12-17. Nothing was downloaded beyond the first 32 MiB (33 554 432 B) of the GGUF.
The header turned out to be 10 996 621 B, so that was enough. Parser: `scripts/baseline/gguf_header.py`
(plain Python, no gguf-py).

Repos (both exist under the expected names, no search needed):
- `https://huggingface.co/Qwen/Qwen3.8-27B/resolve/main/config.json`
- `https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/resolve/main/Qwen3.8-27B-UD-Q4_K_M.gguf` (HTTP Range `0-33554431`)

## config.json (Qwen/Qwen3.8-27B)

`architectures = Qwen3_5ForConditionalGeneration`, `model_type = qwen3_5`, `transformers_version 5.8.0.dev0`.
`text_config` (`qwen3_5_text`):

| Field | Value |
|---|---|
| num_hidden_layers | 64 (48 `linear_attention` + 16 `full_attention`, full attention at layers 3, 7, ..., 63; `full_attention_interval` 4) |
| hidden_size / intermediate_size | 5120 / 17408 |
| num_attention_heads / num_key_value_heads / head_dim | 24 / 4 / 256 |
| attn_output_gate | true (`attn_q` carries [q or gate] per head: 24 x 256 x 2 = 12288) |
| linear_num_key_heads / linear_num_value_heads | 16 / 48 |
| linear_key_head_dim / linear_value_head_dim | 128 / 128 |
| linear_conv_kernel_dim | 4 |
| partial_rotary_factor / rope_theta / mrope_section | 0.25 (64 of 256 dims) / 1e7 / [11, 11, 10], interleaved |
| vocab_size / tie_word_embeddings | 248 320 / **false** |
| max_position_embeddings | 262 144 |
| mtp_num_hidden_layers | 1 |
| dtype | bfloat16 |

It also has a 27-layer vision tower (`vision_config`, hidden 1152, out 5120) in the HF repo. The text GGUF
doesn't contain it; vision is in separate `mmproj-*.gguf` files (0.93 GB).

## GGUF header (Qwen3.8-27B-UD-Q4_K_M.gguf)

- File size **16 564 259 744 B** (`Content-Length` and `X-Linked-Size` from HF both agree, and the HF tree API
  says the same). GGUF v3, 866 tensors, 50 metadata keys, general.file_type 15 (MOSTLY_Q4_K_M), quantized by Unsloth with an imatrix.
- `general.architecture = qwen35`, `qwen35.block_count = 65`: 64 layers **plus block 64, the MTP/nextn head**
  (`blk.64.nextn.eh_proj`, `enorm`, `hnorm`, `shared_head_norm`, and a full-attention block). Decode doesn't use it.
- `embedding_length 5120`, `feed_forward_length 17408`, `head_count 24`, `head_count_kv 4`, `key_length = value_length = 256`,
  `rope.dimension_count 64`, `rope.freq_base 1e7`, `rope.dimension_sections [11,11,10,0]`, `full_attention_interval 4`.
- SSM keys: `conv_kernel 4`, `state_size 128`, `group_count 16` (key heads), `time_step_rank 48` (value heads), `inner_size 6144` (48 x 128).
- Tokenizer: `gpt2` BPE, pre `qwen35`, 248 320 tokens, 247 587 merges, eos 248046, bos 248044, padding 248055.

### Tensor naming: **split** variant

- Linear-attention block (`blk.0`): `attn_norm`, `attn_qkv` [5120 x 10240], `attn_gate` [5120 x 6144],
  `ssm_alpha` [5120 x 48], `ssm_beta` [5120 x 48], `ssm_conv1d` [4 x 10240], `ssm_a`, `ssm_dt.bias`, `ssm_norm` [128],
  `ssm_out` [6144 x 5120], `post_attention_norm`, `ffn_gate`, `ffn_up`, `ffn_down`.
- Full-attention block (`blk.3`): `attn_norm`, `attn_q` [5120 x 12288], `attn_k` [5120 x 1024], `attn_v` [5120 x 1024],
  `attn_q_norm`, `attn_k_norm` [256], `attn_output` [6144 x 5120], `post_attention_norm`, `ffn_*`.
- Top level: `token_embd.weight` (Q4_K), `output.weight` (Q6_K, separate from the embedding), `output_norm.weight`.
- No merged `attn_qkv_gate` or `ssm_beta_alpha_cat` tensors in this file.

### Quantisation mix: not a plain Q4_K_M

This is an Unsloth "UD" dynamic quant. Tensor counts: F32 360, Q5_K 142, IQ4_XS 142, Q8_0 107, Q4_K 74, Q6_K 28, IQ4_NL 9, Q3_K 2, IQ3_S 2.
Approximate bytes by type (tensor offset gaps, so includes alignment padding): IQ4_XS 5.70 GB, Q5_K 5.23 GB, Q4_K 3.14 GB,
Q6_K 1.80 GB, IQ4_NL 0.43 GB, Q8_0 0.09 GB, Q3_K 0.08 GB, IQ3_S 0.08 GB, F32 0.01 GB.

Consequences:
- research.md D4's "minimum set" (F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K) is **not enough** for this file: **IQ4_XS is the
  biggest single type (about a third of the file)**, plus IQ4_NL, IQ3_S and Q3_K. The plain `Qwen3.8-27B-Q4_0.gguf` (16.06 GB)
  would avoid IQ types but is a different quant.
- It does **not fit in the RTX 3080 Ti's 12 GB**. Bytes read per decoded token (all block-0..63 tensors plus `output.weight`,
  not `token_embd`, not the MTP block) are about 15.5 GB, so even on a 24 GB card at 912 GB/s the ceiling is about 59 tok/s.
  On this machine the 27B model is a load/parse/correctness target, or needs partial offload; it is not a speed target.

## Verified vs assumed

Verified: every number above comes from the config.json and the header bytes fetched today. Assumed: the by-type byte
split (derived from offset differences, the last tensor is sized from the file length), and the 59 tok/s figure (arithmetic,
not measured).
