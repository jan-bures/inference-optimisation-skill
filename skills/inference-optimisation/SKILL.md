---
name: inference-optimisation
description: >
  Hill-climb the serving speed and real-world throughput of a local LLM on any hardware
  (NVIDIA, AMD, Intel, Apple Silicon unified memory, multi-GPU) and any quantization
  (GGUF, EXL2/EXL3, NVFP4, STQ, TQ2_0, AWQ/GPTQ, FP8, MLX, BF16): single-user and
  concurrent decode tok/s, speculative decoding (MTP, EAGLE-3, DFlash2, DFly2), prefill
  tok/s, KV cache size and prefix caching, reasoning-budget control, weight/LoRA alignment,
  agentic rescue/critic orchestration, startup time, and TTFT under a memory cap with
  full-context stability. Proactively scans online for new engine releases, open PRs,
  papers, quants, and practitioner benchmarks; computes theoretical ceilings first; runs
  noise- and trajectory-controlled A/B experiments; keeps a ledger; and qualifies winners
  via tiered task evaluation before publishing. Use when asked to optimise, tune, speed up,
  benchmark, or hill-climb a model server (vLLM, SGLang, llama.cpp, ExLlama/TabbyAPI,
  Splash, Strata, Sushi, mlx-serve, oMLX, TensorFold, TensorRT-LLM...), find the maximum
  possible tok/s on a machine, or publish a tuned recipe.
  Triggers: hill climb, tok/s, decode speed, prefill speed, MTP, EAGLE, DFlash2, DFly2,
  draft model, speculative decoding, KV cache, prefix cache, TTFT, startup time,
  reasoning budget, thinking budget, Apple Silicon inference, Metal LLM, theoretical maximum.
---

# Inference optimisation (hill-climbing a model server)

You improve how fast — and how effectively — a local model server runs on one machine, with evidence.
The loop is:

1. Inventory the machine and scan the frontier (releases, open PRs, papers, quants).
2. Calculate the theoretical ceiling (`THEORY.md`).
3. Measure the baseline (cold + warm prefix hit, greedy `T=0.0` + target `T`, memory peak).
4. Change one thing.
5. Measure it against interleaved controls (`ctl → cand → ctl`), verify outputs/stability, and log wins and failures in `PLAN.md`.
6. Repeat until plateau (with a fresh frontier scan before declaring done), then qualify via tiered task evaluation and publish a clean pinned build.

Detailed references, read when needed:

- `references/frontier-research.md`: mandatory online frontier-scanning workflow (GitHub releases/PRs, arXiv, Hugging Face, X/blogs), late-2026 watchlist, triage rubric, and promotion gates.
- `references/ceilings.md`: how to compute theoretical maxima (dense, MoE, looped-depth, SSD-streamed MoE) with Intel Arc B390 and 64 GB Apple Silicon worked examples.
- `references/methodology.md`: measurement pitfalls, `T=0.0` greedy control for speculative trajectory variance, real-denominator agent metrics, tiered recursive evaluation, zero-secret proxy isolation, and unified-memory accounting.
- `references/levers.md`: levers by area, ordered by typical payoff, with measured evidence (tagged `[G]`/`[S]` and `[L]`/`[E]`).
- `references/weight-engineering-and-orchestration.md`: quantization/weight surgery, exact LoRA base alignment (`edit.pt` inversion), BF16 ULP survival, GGUF security gating, reasoning-budget enforcement, and KV-cache-safe agentic orchestration (`Cortheon`-style rescue & critic).
- `references/gotchas.md`: engine- and hardware-specific traps (vLLM, SGLang, llama.cpp, ExLlama, Splash, Strata, Sushi, MLX/oMLX/TensorFold, Intel, NVIDIA, Apple Silicon, AMD).
- `references/publishing.md`: security/integrity gates, pinning, clean builds, acceptance gates, and reports.
- `scripts/`: an engine-agnostic harness (`bench.py`, `ceiling.py`, `mem.sh`, `queue.sh`).

## 0. Before touching anything

- **Write down the targets and constraints** the user gave. Ask only if one is missing and it changes what you do.
  - Metrics that matter: c1 decode, cN decode, prefill at several lengths, warm prefix TTFT, startup, and real-task solve rate / wall time per solved task (not just raw thinking-off tok/s).
  - Memory cap (and on Apple Silicon: `iogpu.wired_limit_mb` ceiling and free disk floor `>= 40 GB` to prevent swap/APFS thrash).
  - Context length and concurrency that must stay stable.
  - Which quality changes are allowed: lossless only, or labelled lossy trades (e.g. int8 prefill, aggressive KV quant, expert miss skipping).
- **Inventory the machine:**
  - accelerator, memory type and size, and whether memory is unified;
  - driver/OS, engine version/commit, model, quantization, current launch command;
  - if streaming MoE experts from NVMe, measure uncached (`F_NOCACHE`/`O_DIRECT`) random read bandwidth across 1–16 threads.
- **Measure, don't trust spec sheets:**
  - real memory bandwidth (device copy);
  - real matmul throughput (large GEMM at 4096³ and 8192³);
  - clocks and thermals under load.
- **Read any existing experiment log for this machine and model.** Never rerun a rejected experiment without a new reason.
- **Create the working directory:**
  - `PLAN.md`: a timestamped log of every experiment, with numbers, verdict, and reason.
  - `THEORY.md`: the ceilings.
  - `ledger.jsonl`: one line per run, from the harness.
  - `configs/`: one JSON per run.
  - `best-config.json`.

## 0.5. Proactive online frontier scan (mandatory)

Static knowledge goes stale within days in local LLM serving. **Before launching a new hill-climb — and again before declaring a plateau — run a targeted online scan** following `references/frontier-research.md`:

1. **Target engine releases *and* open PRs:** check recent tags, release notes, and active non-draft PRs (many high-ROI fixes like prefix-cache preservation, KV quant, or tool-call whitespace handling sit in open PRs weeks before a tag).
2. **Sibling engines on the same hardware:** switching to a hardware-native engine (e.g., Metal-native Splash/Strata/Sushi on Apple Silicon, or SGLang/vLLM/ExLlama on XPU/CUDA) often delivers **2–6×** more than tuning flags on a mismatched backend.
3. **Research papers, whitepapers, Hugging Face, and practitioner posts (arXiv, HF, X/blogs):** scan for new speculative drafters (`DFlash2`, `DFly2`, `EAGLE-3`, quantized draft KV), low-bit quant formats (`NVFP4`, `STQ`, `TQ2_0`, `EXL3`, `TFQ3`), harness-adapted LoRAs, and test-time/budgeting methods.
4. **7-day freshness rule & provenance tags:** treat any finding older than 7 days as potentially superseded; tag every number `[L]` (locally measured), `[E]` (external/literature), `[T]` (theoretical), or `[U]` (unverified).
5. **Mandatory promotion gate:** nothing found online goes straight to production. Every candidate must pass: SHA-256 + GGUF integrity/security check → isolated staging dir/port → interleaved greedy `T=0.0` + target-`T` smoke A/B under a single-GPU lock → tiered real-task eval → rollback-safe promotion.

## 1. Ceilings first

Compute the theoretical maximum for each metric before optimising (`scripts/ceiling.py`, `references/ceilings.md`):

- **Decode is memory-bandwidth bound.** Count the bytes read per emitted token:
  - dense weights (multiply by `loop_visits` for looped-depth transformers);
  - active experts: `top-k ÷ experts × expert bytes` (for SSD-streamed MoEs, add `misses × expert_bytes / measured_ssd_gb_s` — and keep speculation OFF when expert cache hit rate is `< 97%`);
  - LM head;
  - KV read at the working context (plus recurrent SSM/GDN state read+write).
  - Divide by measured bandwidth.
  - Speculative decoding divides target bytes by accepted length `a`, adds draft bytes (prune the draft LM head!), and widens the routed-expert union by `1 - (1 - top_k/n_experts)^(k+1)`.
- **Prefill is compute bound** (unless SSD expert thrashing makes it I/O-bound). FLOPs per token ≈ `2 × active params` plus attention `4 × full_attn_layers × heads × head_dim × (L/2)`. Divide by ~50% of measured peak for a practical ceiling.
- **TTFT floor:** one forward pass plus tokenize and schedule (and near-zero on warm prefix-cache hits).
- **Startup floor:** weight read from disk or page cache plus allocation, assuming JIT/metallib/graph caches persist.
- **KV:** bytes per token per layer × layers that actually have KV (hybrid models have few), plus recurrent state slots. That gives how many full-length sequences fit under the memory cap.

Report progress as a percentage of the practical ceiling. If the user's target is above the physics, say so early with the arithmetic.

## 2. Ground rules (non-negotiable)

1. **One change per experiment.** Give each its own config file. Derive new configs from the current best.
2. **Control for noise *and* trajectory variance.** Run-to-run noise is typically ±5–10%, and at `T > 0` speculative acceptance can swing ±25% across sampled token paths.
   - Take ≥6 decode samples per run from a fixed prompt panel and use the median.
   - Gate engine/kernel/draft changes on **both** greedy `T=0.0` (identical token path) and target `T`.
   - Run controls on both sides of each candidate: `control → candidate → control`.
   - Accept only if the candidate beats both neighbouring controls on its target metric and regresses nothing by more than ~3%. Repeat any surprising win.
3. **Keep the environment fixed.** Stay on AC power, on a fixed performance profile, with an idle host and no other GPU jobs.
   - Make the harness refuse to run otherwise; void the run if state changed.
   - Restore any changed power profile or canonical default model when you finish, and tell the user.
4. **Run one GPU job at a time.** Serialize them with a lock (`scripts/queue.sh` or fair-lease admission `--capacity 1`).
   - Never use `pkill -f`/`pgrep -f` patterns that can match your own shell.
   - Detach long queues (`setsid nohup … &`) so they survive agent restarts.
5. **Enforce memory and disk ceilings with a watchdog** that kills the run.
   - On unified memory, GPU allocations bypass cgroup counters and `MemAvailable`. Measure driver residency (`drm-resident-*` in `/proc/<pid>/fdinfo`, `nvidia-smi`, or `vm_stat`/`footprint`/`iogpu.wired_limit_mb` on Apple Silicon) plus process anonymous memory, and maintain a free disk floor (`>= 40 GB` on macOS).
6. **Stability & output-integrity gates.** A config is only "best" after it passes:
   - long-context retrieval with needles at ~50% then ~85–100% context, answered exactly;
   - a concurrent full-length soak if the KV pool is sized for N users;
   - a tool-calling round trip and zero unexpected `finish_reason="length"` (`LEN_CUT`) cutoffs;
   - a greedy output equivalence check if the change claims to be lossless.
7. **Never force-kill a server mid-batch, and never block swaps on `/usr/sbin/purge`.** Abort requests, wait for drain, then stop with a timeout. Forced stops mid-prefill cause GPU driver faults, and unguarded `purge` on macOS can wedge permanently in kernel `U`-state.
8. **Verify outputs, not just speed.** Flag looping output, `LEN_CUT` truncation, failed requests, and an idle GPU. A suspiciously fast result (e.g. a 2-bit repetition loop) is usually broken output.
9. **Log everything in `PLAN.md`,** including failures and why they failed. Negative results are the most reusable output.
10. **Zero-secret hygiene:** never ask twice for a saved credential, never print or log it, never store API keys in eval `.env`/TOML/Docker files (use an SSH-relayed loopback proxy that reads the key only on the inference host and redacts responses), and secret-scan before pushing.

## 3. The loop

```
frontier scan → baseline → profile → pick lever (ceiling gap × likelihood) → config → A/B (T=0 & target T)
                   ↑                                                                           ↓
                   └──────── update best-config + PLAN.md + ledger ←── accept / reject ────────┘
```

### Lever order

Highest real-world ROI first; see `references/levers.md` and `references/weight-engineering-and-orchestration.md` for measured evidence.

0. **Engine & model-quant fit (2–6×):** pick an engine with native kernels for the hardware and quant format (e.g., Super-Splash/Strata/Sushi on Apple Silicon; SGLang/vLLM/ExLlama on XPU/CUDA).
1. **System policy & reasoning-budget control (1.4–3.3× task wall time):**
   - Thinking tokens often account for >90% of output in agentic work; cap reasoning budgets while reserving `>= 1,024` tokens for final edits/tool calls.
   - Enforce `thinking_token_budget` even on `opens_own_message` models when `reasoning_effort` is `"none"`/`"off"` (prevents 8,192-token length-cut kills).
   - Match `reasoning_effort` to the model's training distribution, and always pass explicit tight thinking budgets on auxiliary critic/rescue calls.
2. **Prefix caching & cache-preserving prompts (10–100× follow-up TTFT):**
   - Explicitly enable prefix caching (and persistent SSD cache where supported) and confirm `cached_tokens > 0`.
   - Never mutate `messages[0]` for dynamic injections; append dynamic notes to the trailing `tool`/`user` turn.
3. **Persistent JIT, compile, metallib, and graph caches** (startup −50–70%). Use eager safetensors loading where mmap is slow.
4. **Decode graphs** (CUDA/XPU graphs): often ~2× c1 on their own.
5. **Speculative decoding (`DFlash2`, `DFly2`, `MTP`, `EAGLE-3`, `--lookup-chain`):**
   - Sweep draft length per concurrency and context; measure per-step time and acceptance separately.
   - Prune the draft LM head's vocabulary; keep sampling on GPU; verify with decode-style attention (`--verify-rows all`).
   - Disable speculation on SSD-bound MoEs until expert cache hit rate `>= 97%`, and on grammar-constrained spans if the backend lacks grammar-masked verify.
6. **KV cache quantization, concurrency & state sizing:**
   - A/B KV quantization (`--kv-quant 8` / FP8) — can deliver `+30%` decode on some engines or hurt on few-KV-layer models.
   - Size KV pools to `N × context` and size hybrid SSM/GDN state slots explicitly; check whether `--parallel > 1` silently disables Metal DFlash2.
7. **Prefill & SSD-streaming policy:**
   - Tune chunk size, swap in a faster attention library, test labelled int8/fp8 prefill GEMMs, avoid MoE padding cliffs.
   - For SSD-streamed MoEs: scan-resistant SLRU eviction, multi-reader NVMe fills, and expert pruning (`RCO`/`HOPE`) to convert I/O-bound prefill into compute-bound prefill.
8. **Weight engineering & KV-cache-safe agentic orchestration** (`references/weight-engineering-and-orchestration.md`):
   - Align base weights before merging LoRAs (exact rank-2 `edit.pt` inversion via APFS CoW; BF16 ULP survival audit + stochastic rounding; never transplant tensors across mismatched quant manifolds).
   - Keep normal tool turns at `B=1` passthrough; trigger parallel/serial rescue (`B=3` on batched engines, `B=1` on single-slot engines) only on failure/stagnation milestones and pre-stop PR-review audit.
9. **Kernel work:** profile, read the ISA / Metal counters, fix the dominant kernel. Do this only after config/policy levers plateau, with bit-exact or tight-KL checks across all row counts `M`.

### When a lever fails

- **If kernel-count reductions (fusion) give nothing** under graphs, time is inside the main kernels. Stop fusing.
- **If higher acceptance doesn't give higher tok/s,** the draft or expert-union verify costs too much. Measure per-step time.
- **If a weird result appears,** suspect the measurement first: `T=1.0` speculative trajectory variance, chunk-counted tokens, mis-sized prompts, prefix cache hits, thermal/battery state, or repetition loops.

### Plateau

Declare a plateau when three consecutive levers land inside noise. **Before stopping, run a fresh Phase 0.5 online frontier scan** to verify no newly released engine tag, PR, or quant unlocks the bottleneck. Then write a `STATUS` section in `PLAN.md` with:

- best numbers vs baseline vs ceiling;
- what limits further gains, with evidence;
- a ranked list of remaining levers and their estimated cost.

Keep the loop alive at a slower cadence if the user said "don't stop", or hand back cleanly.

## 4. Tiered evaluation, qualification & publishing

See `references/publishing.md` and `references/methodology.md`.

- **Anti-overfitting discipline:** all inference, prompt, harness, and critic/rescue improvements must be 100% general — never special-case benchmark task names, repos, or hidden tests.
- **Tiered recursive evaluation:** start comparisons and hill-climbing at a fast **`quick`** tier (~25–45 min across hard real-repo tasks + scientific/terminal/feature coding slices). Stop early on clear losses; escalate recursively (`quick → standard → full`, passing `--escalate-from` to skip/reuse already-completed tasks) **only** when candidates are close or tied.
- **Clean pinned build & security gates:** pin weights by revision, engine by digest/commit, and packages by version; SHA-256 verify artifacts and run GGUF integrity checks (`template=0`, `eof_overlay=0`, `neg_zero_scales=0`); run all acceptance gates + back-to-back A/B against the hill-climb best; secret-scan before publishing.

## 5. Reporting to the user

- **Start with a table:** metric, baseline, now, ceiling, and how it was measured (median of N, `T=0.0` vs target `T`, cold vs warm, thinking on/off, harness, `[L]` vs `[E]`).
- **Then:** what got the gains, why it stops here, known limitations, and any system state changed (power profile, wired limit, canonical default model restored, running servers, uncommitted code, branches to keep).
- **Say plainly** what was not verified.
- **When asked to free the GPU:** drain, stop the server, confirm no processes and idle GPU, restore canonical defaults if applicable, and end any loop.
