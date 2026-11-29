# Proactive Online Frontier Scanning

Local LLM serving moves fast: engine releases, open Metal/CUDA/XPU PRs, new draft heads, quantization formats, and test-time algorithms routinely land week-to-week and outperform months of flag tuning. This module makes online frontier discovery a **first-class, repeatable phase** of every hill-climb.

## 1. Freshness rules & evidence tagging

- **7-day freshness rule:** treat any engine benchmark, "unsupported feature" claim, or quant comparison older than 7 days as potentially superseded. Re-check upstream releases and open PRs at the start of each campaign and again before declaring a plateau.
- **Tag every claim with provenance:**
  - **`[L]` Local empirical:** measured on this machine under controlled, interleaved A/B.
  - **`[E]` External / literature:** reported in an upstream release note, PR, paper, or practitioner post (treat as a prior, never as proof on your hardware).
  - **`[T]` Theoretical:** derived from roofline/byte/FLOP arithmetic.
  - **`[U]` Unverified:** mentioned online without reproducible methodology or code; never promote without local verification.
- **Never conflate metrics across sources:**
  - prefill vs decode;
  - `T=0.0` greedy vs `T=1.0` sampled speculation;
  - KLD/perplexity vs multi-turn Docker coding-agent solve rate;
  - 128 GB+ fully-resident runs vs 64 GB SSD-streamed runs.

## 2. Four-channel search workflow

Run all four channels concisely when scoping a new model/hardware pair or breaking a plateau:

### Channel A — GitHub releases & open PRs
Do not stop at the latest release tag. High-ROI fixes often live in active non-draft PRs for days or weeks before tagging.
- **Distinguish patchability:** pure Python/router/frontend PRs (prefix-cache preservation, tool-call whitespace holding, thinking-budget enforcement) can be cleanly rebased and unit-tested immediately; compiled `.metal`/CUDA/C++ kernel PRs should be tracked until prebuilt binaries or reproducible source builds land.
- **Query patterns:**
  - `<engine repo> releases latest 2026`
  - `site:github.com/<org>/<engine>/pulls "<model family>" OR "kv" OR "speculative" OR "prefix"`
  - Check both your current engine **and** sibling engines targeting the same hardware/quant.

### Channel B — arXiv preprints & technical whitepapers
Scan `cs.LG`, `cs.CL`, `cs.AR`, and `cs.DC` for practical inference, quantization, speculative decoding, KV compression, and test-time scaling advances:
- **Query patterns:**
  - `site:arxiv.org "speculative decoding" OR "DFlash" OR "EAGLE" OR "draft KV" 2026`
  - `site:arxiv.org "KV cache quantization" OR "prefix cache" OR "MoE" "offloading" OR "pruning" 2026`
  - `site:arxiv.org "overthinking" OR "thinking budget" OR "test-time scaling" coding agent 2026`

### Channel C — Hugging Face quants, drafters & harness-adapted LoRAs
Scan for natively co-adapted low-bit quants, new draft models (`DFlash2`, `DFly2`, `MTP`, `EAGLE-3`), and harness-adapted LoRAs:
- **Audit before downloading:** inspect file manifests, shard sizes, LFS SHA-256 digests, and whether heavy shared tables (e.g. `PLE-only.gguf`, `mmproj`, Engram tables) can be reused from existing local models via symlinks or CoW copies instead of re-downloading.
- **Verify base-weight compatibility:** check whether a LoRA was trained on stock weights or an abliterated/modified derivative (see `references/weight-engineering-and-orchestration.md`).

### Channel D — X / practitioner blogs / benchmark writeups
Practitioners often post new quant recipes, kernel bottlenecks, and real-world agent failure modes days before formal release notes.
- **Rule:** treat every social post as a **lead**, never as ground truth. Trace every claim back to a PR, commit, paper, checkpoint, or reproducible benchmark script before spending GPU time.

## 3. High-signal watchlist (snapshot: late Nov 2026 — re-verify dates live)

### Apple Silicon / Metal engines
- `incoai/splash` (`1.7.4+`): NVFP4/BF16 Inkling-2 & dense/MoE Metal server; watch open PRs for prefix-cache preservation (`#882`), tool whitespace handling (`#883`), arena aliasing (`#850`), and activation/SWA updates.
- `Niko1221/Strata` (`0.1.70+`): Metal GGUF/IQ-packed `TQ2_0`/`noPLE` + `DFlash2` + `--lookup-chain`; watch Metal KV & Hy4/Flash-Next PRs (`#7120`, `#7367`, `#7384`, `#7397`).
- `beamivalice/sushi` (`v1.8.1` / `v1.8.2+`): `STQ` / `EXL3` / `DFly2` / `SSD-budget` streaming + native vision + precompiled `sushi.metallib`; watch Cooler concurrency and bug-hunt PRs (`#140`).
- `ddalcu/mlx-serve` (`v26.11.4+`): MLX Metal serving; watch NAX split-K affine KV (`#1367`).
- `jundot/omlx` (`v0.8.4+`): ultra-long prefill (`100K–210K`), `LoopCD`, batched Lightning MTP (`#5680`), malformed tool reporting (`#5722`).
- `ashhart/TensorFold` (`v1.3.7+`): Metal `TFQ3` (`#4974`, `#5506`), Inkling MLX 4-bit g64 (`#5208`), GLP control vectors (`#5330`).
- `vllm-project/vllm-metal` (`v0.34+`) and `magnitudedev/magnitude` (`0.3.7+`, 3-tier SSD streaming).

### Cross-platform engines (CUDA / XPU / ROCm / CPU)
- `vllm-project/vllm`, `sgl-project/sglang`, `ggml-org/llama.cpp`, `turboderp-org/exllamav3`, `NVIDIA/TensorRT-LLM`, `sybil-solutions/trellis-serve`, `sybil-solutions/local-ai-registry`.

### Agentic orchestration, security & HF orgs
- `ashhart/Cortheon` (agentic rescue, pre-stop critic, consensus), `Root0ne/gguf-radar` (GGUF static security scanner), `Tencent/AngelSpec`.
- High-signal HF orgs for quants/adapters/drafters: `agentionai`, `beamster`, `ISTA-DASLab`, `harness-hub`, `nokeepai`, `mlx-community`, `TensorFold`.

### Late-2026 literature snapshot `[E]`
- **Speculative decoding:** `DFlash` / `DFlash2` (block-diffusion drafting), `DFly2` (`arXiv:2611.34776` — shares target KV and sparse-attention indices with zero extra draft KV), `EAGLE-3`, and **Quantized Draft KV (`K4V4`)** (Nov 2026 arXiv — per-channel K / per-token V cuts draft KV `>66%` with `~1.3%` relative acceptance drop).
- **KV & weight quantization:** `TurboQuant` (`~3-bit` rotated + sign-residual KV compression for `~5×` context capacity), `SpinQuant` (`arXiv:2405.16406`), `QuaRot` (`arXiv:2404.00456`), `GSQ` (`arXiv:2604.18556`).
- **MoE pruning:** `HOPE` (`arXiv:2609.18916`, `+6.1%` over REAP at 50% pruning — useful for memory/prefill fit, watch calibration-domain drift).
- **Reasoning budgets & agentic test-time scaling:** `arXiv:2606.00206` (`think_penalty`: `12–23%` shorter CoT, cuts quantized overthinking errors up to `58%`), `arXiv:2604.10739` (*When More Thinking Hurts*), `arXiv:2604.16529` (*Scaling Test-Time Compute for Agentic Coding*), `arXiv:2605.20473` (*DiffCodeGen*), `arXiv:2609.26779` (*CliffCompaction*), `arXiv:2610.31778` (lossy conversation summaries drop `~1/3` of user constraints — prefer KV prefix caching and structured non-mutating digests).

## 4. Five-point triage checklist (before downloading or building)

Reject early if a candidate fails any check:

1. **Hardware, wired-memory & disk fit:** Does it actually fit under the wired/VRAM cap (plus `>= 4–5 GiB` scratch + KV) and preserve the free disk floor (`>= 40 GB`)?
2. **Native engine parity:** Does an actively maintained engine on *this* hardware have fast kernels for the quant/architecture, or will it fall back to slow dequantization?
3. **Real-task metric validity:** Is the claim backed by real task solve rates or end-to-end throughput, or only perplexity/KLD/thinking-off toy prompts?
4. **Dominance check:** Does it plausibly beat the current Pareto leader on speed, memory, context, or solve rate — or is it strictly dominated?
5. **Base-weight & license compatibility:** For LoRAs/patches, does the exact base manifold match (no uninverted abliteration or mismatched quant grid)?

## 5. Mandatory promotion gate (5 steps)

Never hot-swap an unverified online discovery into a production route:

1. **Artifact integrity & security gate:** verify LFS SHA-256 digests on all downloaded weights/binaries; run `gguf-radar` / `verify_gguf.py` on every third-party GGUF (`template=0`, `eof_overlay=0`, `neg_zero_scales=0`; inspect `dead_blocks`).
2. **Isolated staging:** unpack/build into a dated staging directory and test on a separate port with an isolated cache directory (never clobber the live binary or cache).
3. **Controlled interleaved micro-A/B:** under a single-GPU lock, run `control → candidate → control` at **both** `T=0.0` greedy and target `T`, checking cold/warm TTFT, `c1`, `cN`, tool calling, `0` length cuts, and peak memory.
4. **Tiered real-task eval:** run the fast `quick` multi-axis suite first; escalate to `standard` → `full` (via `--escalate-from`) only if the candidate matches or beats the incumbent.
5. **Atomic promote + rollback + reclaim:** keep a dated backup of the previous launch script/binary, verify live health and canonical default restore, and reclaim rejected staging artifacts to preserve disk headroom.
