# inference-optimisation

> Private fork of [`sybil-solutions/inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill), extended with Apple Silicon Metal engines (`Splash`, `Strata`, `Sushi`, `mlx-serve`, `oMLX`, `TensorFold`), proactive online frontier scanning, reasoning-budget & weight/LoRA alignment playbooks, KV-cache-safe agentic orchestration, and tiered recursive evaluation.

An agent skill for **hill-climbing the speed and real-world throughput of a local LLM server** on any hardware and any quantization. It covers:

- single-user and concurrent decode
- speculative decoding (`MTP`, `EAGLE-3`, `DFlash2`, `DFly2`, `--lookup-chain`)
- prefill and SSD-streamed MoE caching
- KV cache quantization, sizing, and prefix caching
- reasoning-budget enforcement, weight/LoRA alignment, and KV-cache-safe agentic orchestration
- startup time, TTFT, and proactive online frontier scanning

It works under a memory cap, and every result has to survive full-context stability and real-task gates.

It encodes how we actually got these speedups. It is not a list of flags. The workflow:

0. Scan the frontier online (new engine releases, open PRs, arXiv papers, HF quants, practitioner benchmarks).
1. Compute the theoretical ceiling.
2. Change one thing at a time.
3. Measure against interleaved controls (both greedy `T=0.0` and target `T`).
4. Log every result, including the failures.
5. Gate on long-context retrieval, zero length cuts, and tiered recursive task evaluation (`quick → standard → full`).
6. Qualify a clean, pinned, security-gated build before publishing.

It works with Claude Code and any agent that loads `SKILL.md`-style skills. Any model can also follow it from [`PROMPT.md`](PROMPT.md).

## What we've been able to accomplish

Results from the hill-climbs this skill was distilled from. Every number was measured on the hardware named; see the linked sources for methods and raw data.

| Hardware | Model / quant / engine | Before → after |
|---|---|---|
| **Intel Arc B390 iGPU** (laptop, 64 GB unified LPDDR5X, ~115 GB/s) | Ornith-1.5-35B-A3B, EXL3 4 bpw, SGLang XPU + MTP | Decode, 1 user: 43.6 → **53 tok/s** (median)<br>Decode, 4 users: 84.7 → **103 tok/s**<br>Prefill 32K: 1,037 → **1,660 tok/s**<br>Prefill 256K: 297 → **628 tok/s** (2.1×)<br>KV cache: 264K tokens → **4 × 256K**<br>Startup: 113 → **43 s**<br>Registry Lab gates: decode 28.6 → **41.0**, prefill 255 → **667** |
| **Intel Arc Pro B70** | Qwen3.8-27B, EXL3 4 bpw, vLLM + custom XPU kernels | Decode: **91.2 tok/s** at 1 user, **365** at 16 (prose, thinking on)<br>Same card with llama.cpp Q4_K_M: 25.0<br>Prefill 4K/32K/128K/254K: 1,654/1,434/928/650 → **2,421/2,259/1,415/911**<br>Agent-session replay: 193 → **147 s** |
| **Intel Arc Pro B70** | Same model, SGLang + the same kernels | Decode, 1 user: **82.6 tok/s**, vs vLLM 75.7 on the same card and day |
| **RTX 3090** | Qwen3.8-27B EXL3 3 bpw + MTP | **96.2 tok/s** prose / **141.1** code, 1 user |
| **RTX 3090** | Qwen3.6-35B-A3B EXL3 3 bpw + MTP | **251.7 / 357.9 tok/s**, 1 user |
| **RTX 3090** | Flash-Next EXL3, 256K context | MTP: 45.5 → **65.6 tok/s** |
| **4× H200 NVL** | DeepSeek-V4.1-Flash, vLLM + speculative decoding | Crashed under load → **229.1 tok/s** decode, **17,546 tok/s** prefill; all six gates pass |
| **Apple Silicon (64 GB M5 Max)** | Inkling-2-Mini-Honed, NVFP4, Super-Splash 1.7.4 + DFlash2 + `int8` KV + Cortheon | Decode: **172–235 tok/s** c1, **284 tok/s** c2 (`1.5–5.9×` vs sibling Metal engines)<br>262K ctx (`240K` needle `90.2 tok/s`), `48.5K` warm `99.9%` hit (`0.0–0.1 s` TTFT)<br>Exact `edit.pt` inversion + `opens_own_message` budget fix: `+2/12` solves, `0` length cuts |
| **Apple Silicon (64 GB M5 Max)** | Qwen3.8-Flash-Next (Gyro-M v2), TQ2_0-noPLE, Strata 0.1.70 + DFlash2 + `--lookup-chain 4` | Decode: **137–169 tok/s** sustained even at `45K` ctx (`95.7%` accept, `215 ms` warm TTFT)<br>262K ctx + native vision, `15 GiB` less GPU RAM than 2.6bpw, **8/12** real-repo solves |
| **Apple Silicon (64 GB M5 Max)** | Hy4-Flash, STQ 2.25bpw, Sushi v1.8.1 + DFly2 + `--kv-quant 8` | Decode: 68.1 → **89.1 tok/s** (`+30.8%`), peaking **88–112 tok/s** (`94%` accept)<br>500K ctx, native vision (`0.26 s`), critic budget fix `10–13×` faster, **8/12** real-repo solves |
| **Apple Silicon (64 GB M5 Max)** | GigaChat4-37B-A4B, Q4_K_M, llama.cpp Metal + MTP-3 | Decode: 56.9 → **125.3 tok/s** (`2.20×`), tool call **169.2 tok/s** |

Sources:

- [local-ai-registry](https://github.com/sybil-solutions/local-ai-registry):
  - [Ornith B390 recipe](https://github.com/sybil-solutions/local-ai-registry/tree/main/data/sources/ornith-b390-exl3), with the full hill-climb log in [PR #453](https://github.com/sybil-solutions/local-ai-registry/pull/453)
  - the RTX 3090 and H200 recipes
- [trellis-serve](https://github.com/sybil-solutions/trellis-serve):
  - `xpu/README.md`, `xpu/docs/PROGRESS.md` and `xpu/docs/SGLANG.md` for B70
  - `cuda/README.md` for the RTX 3090
- [qwen-serve](https://github.com/sybil-solutions/qwen-serve)

### Reading the B390 result

That run is the one this skill grew out of. Its ceiling calculation said:

- **Decode:** 100 tok/s for one user was only reachable with two useful speculative drafts. This model's draft head accepts ~14% at depth 2, so the practical target was ~88–97 tok/s. We reached ~55% of it; the rest is GEMV kernel efficiency.
- **Prefill at 256K:** we reached 628 tok/s against a ~670–684 tok/s ceiling.

The skill makes the agent compute this up front, so it can tell you early when a target is above the physics.

## How it works

```
                ┌────────────────────────────────────────────────────────────────┐
  measure HW ─▶ │ THEORY.md: bytes/token ÷ bandwidth, FLOPs/token ÷ 50% peak, KV │
                └────────────────────────────────────────────────────────────────┘
                                         │
    baseline ─▶ profile ─▶ pick lever (ceiling gap × likelihood) ─▶ configs/NEW.json
                    ▲                                                     │
                    │                                    queue.sh ctl NEW ctl (serialized, AC-only,
                    │                                    memory watchdog, ≥6 samples, medians)
                    │                                                     │
   PLAN.md + ledger.jsonl ◀── accept only if it beats BOTH neighbouring controls ──┘
          │                    and regresses nothing by >3%
          ▼
  long-context needle gate ─▶ concurrent full-KV soak ─▶ plateau? ─▶ pinned clean build
                                                                      ─▶ acceptance gates ─▶ publish
```

The skill has three parts:

**[`SKILL.md`](skills/inference-optimisation/SKILL.md): the procedure.**
- Inventory, ceilings, ground rules, the loop and lever order.
- When to stop, how to qualify and publish, and how to report.

**[`references/`](skills/inference-optimisation/references): loaded only when needed.**
- [`frontier-research.md`](skills/inference-optimisation/references/frontier-research.md): mandatory proactive online scanning workflow (GitHub releases/PRs, arXiv, HF, X/blogs), late-2026 watchlist, triage checklist, and promotion gate.
- [`ceilings.md`](skills/inference-optimisation/references/ceilings.md): how to compute decode, prefill, looped-depth, SSD-streamed MoE, TTFT, startup, and KV maxima, with Intel Arc B390 and 64 GB Apple Silicon worked examples.
- [`methodology.md`](skills/inference-optimisation/references/methodology.md): measurement traps, greedy `T=0.0` control for speculative trajectory variance, real-denominator agent metrics, tiered recursive evaluation, zero-secret proxy isolation, and unified-memory accounting.
- [`levers.md`](skills/inference-optimisation/references/levers.md): every lever with measured evidence, tagged general vs stack-specific (`[G]`/`[S]`) and local vs external (`[L]`/`[E]`).
- [`weight-engineering-and-orchestration.md`](skills/inference-optimisation/references/weight-engineering-and-orchestration.md): exact LoRA base alignment (`edit.pt` inversion), BF16 ULP survival, GGUF security gating, reasoning-budget enforcement, and KV-cache-safe agentic rescue/critic orchestration.
- [`gotchas.md`](skills/inference-optimisation/references/gotchas.md): known traps in vLLM, SGLang, llama.cpp, ExLlama, Splash, Strata, Sushi, MLX/oMLX/TensorFold, and on Intel, NVIDIA, Apple Silicon, and AMD hardware.
- [`publishing.md`](skills/inference-optimisation/references/publishing.md): pinning, clean builds, security/integrity gates, the six acceptance gates, proving the build matches the best, and results cards.

**[`scripts/`](skills/inference-optimisation/scripts): a small, engine-agnostic harness.** It is standard-library Python plus bash.
- `bench.py` benchmarks any OpenAI-compatible server. It measures:
  - startup and short-prompt TTFT;
  - c1 decode (median of N) and cN aggregate decode;
  - cold prefill at several lengths;
  - long-context needle retrieval;
  - peak memory, with a cap watchdog.

  It flags looping output, failed requests and runs on battery. Token counts come from server usage stats, never from streamed chunks, and everything lands in `ledger.jsonl`.
- `ceiling.py` computes the theoretical ceilings from a JSON of measured bandwidth and FLOPs plus component sizes.
- `queue.sh` is a serialized, detachable run queue, for interleaving control/candidate/control runs.
- `mem.sh` reports a container's real footprint. That includes driver residency on unified-memory GPUs, which cgroups don't see.

## Install

Claude Code (user-level):

```bash
git clone https://github.com/sybil-solutions/inference-optimisation-skill
mkdir -p ~/.claude/skills
cp -r inference-optimisation-skill/skills/inference-optimisation ~/.claude/skills/
```

Then ask, for example:

- "hill-climb decode and prefill for the model on :8000 under a 40 GiB cap"
- "what's the theoretical max tok/s for this model on this machine?"

Other agents: point them at `skills/inference-optimisation/SKILL.md`, or paste [`PROMPT.md`](PROMPT.md) as the task prompt.

## Quick start without an agent

```bash
S=skills/inference-optimisation
python3 $S/scripts/ceiling.py $S/examples/ceiling-ornith-b390.json        # ceilings
mkdir -p configs && cp $S/examples/config-existing-server.json configs/base.json   # edit base_url/model
python3 $S/scripts/bench.py run configs/base.json --long 131072            # one run
bash $S/scripts/queue.sh base cand base                                     # interleaved A/B
python3 $S/scripts/bench.py show                                            # ledger table
```

## Principles that carried the most weight

- **Ceilings first.** If you don't know the maximum, you can't tell whether 53 tok/s is great or bad, or whether "100 tok/s" is possible.
- **Noise is ±5–10%.** Most single-run "wins" are drift. Interleave controls and use medians.
- **Measure what matters:**
  - real tokens, not stream chunks;
  - real prompt lengths, from the tokenizer;
  - real memory, including GPU residency on unified memory.
- **Speculative decoding is about per-step cost, not acceptance.**
  - Prune the draft head's vocabulary.
  - Sweep draft length per concurrency and context.
  - Keep sampling on the GPU.
- **Prove full-context stability** with exact-match needles and a concurrent full-KV soak before calling anything "best".
- **Write down failures.** Most of the value in `PLAN.md` is the list of things that did *not* work and why.

## Contributing

PRs with new levers, gotchas or results are welcome. Each needs the hardware, model, quantization, engine version, before → after numbers, how they were measured, and a link to raw data.

## License

MIT
