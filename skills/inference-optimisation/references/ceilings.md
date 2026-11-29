# Computing theoretical ceilings

Measure the hardware; don't trust the spec sheet. A device-to-device copy of a large buffer gives realistic bandwidth. A large square FP16/BF16 GEMM (4096³ and 8192³) gives realistic compute; the larger one shows thermal and clock drop. Practical ceilings below assume about 100% of *measured* bandwidth and about 50% of measured peak FLOPs.

## Decode (memory bound)

Bytes read per target forward at short context:

```
B_target = dense_weight_bytes                    # attention / linear-attention, shared experts, router, norms
         + expert_bytes × (top_k / n_experts)    # MoE: only routed experts are read
         + lm_head_bytes                         # often 10–25% of the total on large vocabularies!
         + kv_bytes_per_token × context          # grows with context; dominates at long context
         + recurrent_state_bytes × 2             # SSM / GDN state read + write, if hybrid
```

Use the checkpoint's tensor sizes, which already include quantization. Don't use parameter count × bits.

With speculative decoding (k drafts, accepted length `a` tokens per step):

```
verify_bytes ≈ dense + lm_head + expert_bytes × (1 − (1 − top_k/n_experts)^(k+1))   # union of routed experts
draft_bytes  ≈ k × (draft_layer_bytes + draft_lm_head_bytes)                         # prune the draft head!
bytes_per_emitted_token = (verify_bytes + draft_bytes) / a
c1_ceiling = measured_bandwidth / bytes_per_emitted_token
```

For a concurrency of N, dense weights are read once per step for all streams; experts follow the union of all rows' routing; KV is per stream. The aggregate ceiling therefore grows almost linearly with N until the expert union and per-stream KV dominate the bytes.

## Prefill (compute bound)

```
flops_per_token ≈ 2 × active_linear_params
                + 4 × n_full_attn_layers × n_heads × head_dim × position   (causal: average position = L/2)
                + linear-attention / SSM terms
prefill_ceiling(L) ≈ 0.5 × measured_peak_flops / mean_flops_per_token(L)
```

Int8/FP8 tensor cores double the peak for the parts that use them. For MoE, small per-expert row counts at a given chunk size lower GEMM efficiency; that is usually the biggest gap.

## TTFT, startup, KV

- **Short-prompt TTFT floor:** one forward pass (bytes ÷ bandwidth) plus tokenize and schedule. That is typically 30–60 ms on a laptop and a few ms on datacenter GPUs.
- **Startup floor:** weight bytes ÷ disk or page-cache speed, plus allocation. That is about 10 s when kernel JIT, autotune and graph-capture caches persist.
- **KV:** `bytes/token = n_kv_layers × 2 × n_kv_heads × head_dim × bytes_per_elem` (+ the draft layer's own KV). Then `max_full_length_streams = (memory_cap − weights − state − runtime) / (bytes/token × context)`.

## Worked example: Ornith-1.5-35B-A3B (Qwen3.5-MoE hybrid), EXL3 4 bpw, Intel Arc B390 iGPU

**Hardware (measured):**
- 115 GB/s copy bandwidth on 64 GB of LPDDR5X (153.6 GB/s spec).
- 35.8 TFLOPS FP16 at 4096³, dropping to 20 at 8192³.

**Model:** 40 layers: 30 GDN linear-attention plus 10 full-attention. 256 experts, top-8.

| Component | GB / target token |
|---|---:|
| Routed experts: 16.26 GB × 8/256 | 0.508 |
| Dense: GDN 0.515 + full attention 0.137 + shared expert 0.064 + router 0.042 | 0.758 |
| LM head (6-bit, 248K vocab) | 0.382 |
| **Total** | **1.648** |

**Single-user decode ceilings (practical, at 115 GB/s):**

| Mode | GB per emitted token | Ceiling |
|---|---:|---:|
| No speculation | 1.68 | 68 tok/s |
| 1 MTP draft, full draft head, a = 1.85 | 1.38 | 83 tok/s |
| 1 draft, pruned 32K-token draft head | 1.19 | 97 tok/s |
| 2 drafts, a ≈ 2.5 | 1.11 | ~103 tok/s |

The pruned draft head, about 8× fewer head bytes, was worth more than an extra draft.

**What happened in practice:**

- **c1 decode:** it reached ~53 tok/s, about 55% of the ceiling. The model's MTP head accepted only ~14% at depth 2, so the 2-draft row was unreachable. The remaining gap was the quantized GEMV kernels, at ~76 GB/s effective in the verify graph.
- **Prefill:** about 670 tok/s practical at 256K versus 628 achieved. Long-context prefill was close to its ceiling.
- **KV cache:** FP8 KV is 10,240 B/token, so 2.7 GB per 256K stream. Four full-length streams fit in about 11 GB under a 46 GiB cap.

`scripts/ceiling.py` does this arithmetic from a small JSON of component sizes.

## Looped-depth transformers & SSD-streamed MoEs

### Looped-depth transformers
When a model loops physical transformer layers across multiple depth visits, multiply the looped physical weight bytes read per token by `loop_visits` (`scripts/ceiling.py` supports optional `"loop_visits"`).
- Example: `Inkling-2-Mini` (24 physical layers, looped core × 3 visits = `5.4B` effective active parameters from `3.4B` physical active / `26.4B` total).

### SSD-streamed MoE decode & prefill rooflines
When routed experts exceed resident GPU/unified RAM and stream from NVMe (`F_NOCACHE` / `O_DIRECT`):

```
decode_ms_per_tok ≈ gpu_forward_ms
                  + (expert_picks_per_tok × (1 - cache_hit_rate) × expert_bytes / measured_ssd_gb_s)
```

- **Speculation warning `[L]`:** a `k=4` verify step touches `~2.9×` as many unique routed experts per layer (`17.4` vs `6` on DeepSeek-V4.1), multiplying SSD cache misses. Keep speculative decoding **OFF** on SSD-streamed MoEs until expert cache hit rate is **`>= 97%`**.
- **Why expert pruning transforms prefill `[L]`:** unpruned full MoEs re-stream `76–80 GB` of non-resident experts per chunk (I/O-bound at `~600 tok/s`); pruning 50% of experts leaves `17–21 GB` non-resident, flipping prefill to compute-bound (`1,000–1,544 tok/s`, `~2×` faster TTFT) while barely changing resident decode speed.

## Worked example: Qwen3.8-Flash-Next (125B-A6B), TQ2_0-noPLE, 64 GB Apple Silicon (M5 Max)

**Hardware (measured `[L]`):**
- `530–557 GB/s` streaming copy (`605 GB/s` read-only, `614 GB/s` nominal), `45–62 TFLOPS` BF16 NAX GEMM.
- Wired GPU cap: `iogpu.wired_limit_mb = 59,392 MiB` (`58.00 GiB`); NVMe `F_NOCACHE` random reads `13.1–13.7 GB/s` at 4+ threads.

**Model:** 48 layers (36 GDN linear-attention + 12 full QSA attention), 512 experts top-10, 248K vocab. Resident `TQ2_0-noPLE` weights `34.99 GiB` + shared external `PLE` + `mmproj`.
- **Decode byte floor `[E/L]`:** `~5.58 GB/tok` → **`9.1–10.5 ms`** byte floor vs `~17.3–18.0 ms` measured GPU forward (GDN `30%`, routed+shared MLP `32%`, attention `21%`, hyper-connections `15%`, `lm_head` `7%`).
- **With DFlash2 + `--lookup-chain 4` `[L]`:** reached **`137–169 tok/s`** even at `45K` context (`85.7%` DFlash2 / `95.7%` lookup-chain acceptance, `215 ms` warm TTFT on `44.9K` cached).
- **KV cache `[L]`:** at `kv8`, only `13 KB/tok` (`1.9 GB` per `147K` stream + `113 MB` GDN state + checkpoints). KV compression is not the bottleneck here; weights + `~4–5 GiB` Metal scratch bind concurrency. See `examples/ceiling-flash-next-m5max-64gb.json`.
