# Levers, by area, with measured evidence

Each lever is tagged:

- **[G]**: general.
- **[S: stack]**: seen on one stack; check whether it applies to yours.

The numbers come from real hill-climbs (see the README's results). Use them as priors, not promises.

## Startup and TTFT

- **[G] Persist every JIT, compile and autotune cache across restarts:** the SYCL/NEO/Triton/Inductor caches, the DeepGEMM cache and `~/.cache`.
  - Arc B390 / SGLang: 113 s → 43 s.
  - 4× RTX PRO 6000 / vLLM: about 22 min → 7 min on later starts.
- **[S: vLLM] mmap weight loading ran at about 60 MB/s on some filesystems:** 26 min for 27 GB. `--safetensors-load-strategy eager` brought it down to seconds.
- **[G] Use one compile worker** (`TORCHINDUCTOR_COMPILE_THREADS=1`) on memory-tight machines. Compile workers held about 6 GiB of transient memory.
- **[G] TTFT for short prompts is mostly scheduling and one forward pass.** Look at tokenizer, chat-template and sampler overheads before kernels.

## Decode

- **[G] Decode graphs (CUDA/XPU graph capture) are the first lever.**
  - Arc Pro B70: 14.4 → 28.4 tok/s.
  - SGLang XPU: 16 → 32 tok/s.
  - vLLM INT4: 11 → 27 tok/s.
- **[G] Speculative decoding, measured per step.**
  - **Prune the draft LM head's vocabulary** to the most-used blocks. The target still verifies against the full vocabulary, so output is unchanged.
    - B70 / vLLM: c1 37.9 → 48.2 (+27%), with 512 of 1,940 blocks (98.6% coverage).
    - B390 / SGLang: +14%, with 256 blocks.
  - **The best draft length depends on concurrency and context:**
    - B70: k=4 won at c1, k=3 at c4, k=2 at c16 (+11%, because more streams fit).
    - B390 at 128K: 1 draft ran 29.6 tok/s vs 15.5 for 3 drafts, although 3 drafts won at short context.
    - Sweep the draft length per workload.
  - **Some MTP heads are weak beyond depth 1.** Ornith-1.5 accepted ~14% at depth 2, so its best was one draft. Measure acceptance per depth.
  - **On bandwidth-poor devices or hard prompts, speculation can lose:**
    - Apple M4: 6.35 → 3.25 tok/s with 3 MTP drafts.
    - llama.cpp MTP on hard prompts: 36.7 vs 45.4 without it.
  - **Verify must use decode-style attention.** Sending k-query verifies to the prefill kernel made step time grow 3.5 ms per 1K tokens of context (47 → 104 ms at 16K). Running each verify row as a decode query: SGLang B70 c1 went 75.7 (vLLM) → 82.6 tok/s.
  - **Keep sampling on the GPU.** A CPU sampler added about 3 ms per step: +10% c1 on B390 when moved to the GPU.
- **[G] Use fewer bytes per weight when bandwidth-bound.** Pick a quant format the hardware decodes natively. On an RTX 3090, AWQ-INT4 beat FP8 because Ampere has no FP8 units.
- **[G] Kernel thread counts and split-K tuned for one card are wrong for another.**
  - B70: 4096 → 1024 threads took code c1 from 48.5 to 56.9.
  - B390: 256 threads was a small win over defaults copied from a larger card.
- **[G] Under graphs, fusing small kernels rarely helps.** Three separate fusion attempts on B390 (fused GEMV, shared-expert fusion, fold attention) were correct and gave 0% gain. The time is inside the big kernels.
- **[G] KV cache dtype is a trade.**
  - FP8 KV halves memory, but halved attention throughput on one flash-attention kernel (39 vs 69–74 TFLOPS). Dequantizing blocks to fp16 with an LSE merge recovered it: 128K prefill 760 → 1,059 tok/s.
  - On a model with KV in only 16 of 64 layers, q8_0 KV went from 45.4 to 27.0 tok/s on llama.cpp.

## Concurrency and memory

- **[G] For hybrid SSM/GDN/Mamba models, state slots and page size cap concurrency, not KV tokens.**
  - SGLang refused to schedule more than 1 request until `--max-mamba-cache-size` was raised.
  - Keeping vLLM's exact 1,600-token block instead of rounding to 2,048 raised c16 from 10 to 14 streams, +17% aggregate.
- **[G] Size the KV pool to N × context deliberately, and prove it with a concurrent full-length soak.** B390: 264K → 1.05M tokens (4 × 256K); the soak found 4/4 needles at a 36.8 GiB peak.
- **[G] Enable prefix caching explicitly** and confirm `cached_tokens` > 0. Some engines disable it silently for hybrid models.
  - 66K-token turn-2 TTFT: 36 s → 0.45 s.
  - 32K-token turn-2 TTFT: 29 s → 0.95 s.
- **[G] Memory outside the framework allocator causes OOMs.** Examples: a library scratchpad, a new primitive per shape, allocator fragmentation. Route scratchpads through the allocator, pad shapes to a few buckets, and use `expandable_segments:True`.
- **[G] Leave headroom.** Over-allocating device memory on Arc livelocked the machine; keep ≥1.5 GB free. vLLM on unified memory checks `gpu_memory_utilization` against free *host* RAM.

## Prefill

- **[G] Chunk size trades prefill throughput against decode stalls for other users.**
  - B70: 8,192 → 2,048 cut the worst stall from 7.1 s to 1.95 s for −4% decode; 4,096 was the compromise.
  - B390: 1,024 → 4,096 combined with INT8 GEMMs was +50% at 32K.
- **[G] Swap in a faster attention library before writing one.**
  - oneDNN fused SDPA: +7–18% over FA2 at 4K–254K.
  - A hand-written flash attention reached only 48 vs 61 TFLOPS.
- **[G] Int8/fp8 prefill GEMMs, a labelled lossy trade.** In a Hadamard-rotated domain, per-row scales suffice. All linears ran 1.89× faster with NLL +0.17% and top-1 agreement 97.2%; decode stayed bit-exact. Prefill is often compute bound, so this pays.
- **[G] Grouped MoE GEMMs: avoid padding cliffs and reuse decoded weights.**
  - Intermediate block sizes for M = 17–48 rows: −5%.
  - A 64-row M-block, which halves weight decode per row: +7% end-to-end prefill on B390, bit-exact.
  - An NT=2 tile fix: +22% at c16 on B70.
- **[G] Profile by stage first.** In one 32K prefill, GEMMs were 40% and already at the int8 ceiling, so further GEMM work was pointless.

## Kernel work (after config levers plateau)

- Write a bit-exact or tight-tolerance test against the old kernel at every row count M you serve.
  - A "−4%" kernel once produced wrong outputs that a two-path test missed.
  - A 4-level lossless check: weights bit-identical → each layer vs fp64 → graph vs eager → model KL.
- Read the ISA. On B70, stride-3 register regions turned into per-element moves; making them planar took the LM head from 4.05 to 1.72 ms.
- Check memory-model fences on new GPU generations. Split-K partial stores on Xe3 needed L1-uncached stores plus a cache-clean fence. Without them, results were silently wrong at some M.
- Measured and rejected on Intel Xe (try with care elsewhere):
  - fused single-kernel linear (serialized tail);
  - software pipelining or prefetch (register spills, M=16 39 → 86 ms);
  - lookup-table codebooks (4× slower than ALU decode);
  - LSC prefetch (noise);
  - async scheduling (0%).

## Apple Silicon / Metal engine selection `[S: Apple Silicon / Metal]` `[L]`

Switching to a Metal-native engine tailored to the architecture and quant format routinely delivers **`1.5–5.9×`** over generic backends on identical weights (measured on 64 GB M5 Max, `iogpu.wired_limit_mb = 59392`):

- **`Inkling-2-Mini` NVFP4 (`262K` ctx, `int8` KV, `DFlash2`, `c=4`):** `Super-Splash 1.7.4` (`172–235 tok/s` coding/tool, `3,386 tok/s` prefill, `240K` needle `90.2 tok/s` zero OOM, `48.5K` warm `99.9%` hit `0.0–0.1 s` TTFT) outperforms `oMLX 0.8.4` (`112.8 tok/s` short, `54.0` at `210K`), `mlx-serve v26.11.4` (`84–98 tok/s`), and `TensorFold 1.3.7` (`54–88 tok/s` DFlash2, `35–38` DSpark) by **`1.5–5.9×`**. Keep `oMLX 0.8.4` for `100K–210K` ultra-long prefill (`2,005–2,502 tok/s`) or `LoopCD-Logits` experiments.
- **`Qwen3.8-Flash-Next` resident on 64 GB (`262K` ctx + native vision):** `Strata 0.1.70` + `Gyro-M v2 TQ2_0-noPLE` (`34.99 GiB` + external `PLE-only.gguf` + `iq_pack --compat-bf16` + `DFlash2` + `--lookup-chain 4`) sustains **`137–169 tok/s`** even at `45K` context (`85.7%` DFlash2 / `95.7%` lookup-chain acceptance, `215 ms` TTFT on `44.9K` cached, `8/12` real-repo solves) using `15 GiB` less GPU RAM than `Sushi 2.6bpw` (`6/12`).
- **`Hy4-Flash STQ-2.25bpw` (`500K` ctx, `49.7–52.2 GB` resident + `118 GiB` SSD Engram, `DFly2`, native vision `0.26–0.29 s`):** `Sushi v1.8.1` with explicit **`--kv-quant 8`** jumped decode **`68.1 → 89.1 tok/s` (`+30.8%`)**, peaking `88–112 tok/s` (`94%` DFly2 acceptance, `--max-concurrent 4` joined Metal rows, `8/12` real-repo solves).
- **`GLM-5.3-Flash 321B 2.4bpw` (`131K` ctx, KLD `0.074`):** `Sushi v1.8.1` (`--ssd-budget-gb 48`, `--max-resident-mem 54GB`, `--vision`, `--kv-quant 8`, `--no-mtp --no-drafter`) gave `5.6 s` boot, `123` resident slots/layer (`87.5%` warm cache hit), and native vision (`4.5–5.0 s`).
- **`GigaChat4-37B-A4B Q4_K_M` on `llama.cpp` Metal + recurrent `MTP-3`** (`--spec-type draft-mtp --spec-draft-n-max 3`): **`2.15–2.20×`** speedup (`56.9 → 125.3 tok/s` instant, `50.2 → 108.0` reasoning, `169.2 tok/s` tool call, `154.4` at `15.6K`).

## Speculative decoding — 2026 updates `[G]`

- **`[S: Splash]` `--verify-rows all`:** **`+18.2%`** decode over `auto` on `Inkling-2-Mini` DFlash2 `[L]`.
- **`[S: Strata]` `--lookup-chain 4`:** `95.7%` acceptance paired with `DFlash2` on `45K`-context agent turns `[L]`.
- **`[E]` Zero-extra-KV drafters (`DFly2`, `arXiv:2611.34776`):** share target KV and sparse-attention indices; **Quantized Draft KV (`K4V4`)** (Nov 2026 arXiv) cuts draft KV `>66%` with `~1.3%` relative acceptance drop.
- **`[G]` Know when to turn speculation OFF:** disable on SSD-bound MoEs when expert cache hit rate is `< 97%` (`k=4` verify widens unique experts `~2.9×`, multiplying NVMe misses) `[L]`, and on grammar-constrained / forced-tool spans if the backend lacks grammar-masked verify `[E/L]`.

## KV cache quantization & prefix caching — 2026 updates `[G]`

- **`[S: Sushi]` `--kv-quant 8` on `Hy4-Flash`:** **`+30.8%`** decode (`68.1 → 89.1 tok/s`) `[L]`.
- **`[S: Splash 1.7.4]` SWA K/V release + `PR #882` + `--max-cache-disk 8GB`:** `~2×` concurrent RAM headroom, `57–85%` fewer SSD cache writes, and **`40×` follow-up TTFT** (`10.64 s → 0.266 s` at `8.3K` ctx) when tools appear mid-conversation `[L/E]`.
- **`[G]` Never mutate `messages[0]` for dynamic injections:** appending rescue/system notes to the trailing `tool`/`user` turn restored **`99.5%` KV reuse (`38,683 / 38,882` tokens, `344 ms` vs `33 s` cold re-prefill)** `[L]`.
- **`[E]` Literature:** `TurboQuant` (`~3-bit` rotated + sign-residual KV compression for `~5×` context capacity); `SGLang RadixAttention` tree prefix reuse.

## SSD-streamed MoE & expert pruning `[G]`

- **Scan-resistant `SLRU` expert eviction (`MacSeek`, 64 GB M5 Max) `[L]`:** **`+61%` session prefill** (`396 → 636 tok/s`), `+26%` 32.6K prefill (`745 → 942`), `+6%` decode (`32.5 → 34.6`).
- **Lossy expert miss skipping (`MACSEEK_SKIP=1` / `--expert-pick-tolerance`) `[L]`:** `+25–33%` decode (`34.6 → 40.7–43.2 tok/s`, KL `0.0007–0.0049`); strictly a labelled lossy trade that must pass real-task gates.
- **Multi-reader NVMe fills `[L/T]`:** `8–16` I/O threads saturate `~13.7 GB/s` uncached NVMe reads vs `~8.5 GB/s` default.
- **Expert pruning (`RCO` / `HOPE`, `arXiv:2609.18916`) `[L/E]`:** treat as a **memory and prefill lever, not a decode-speed lever** (resident decode is unchanged; prefill jumps `~2×` when pruning eliminates SSD expert thrashing). Watch for calibration-domain regressions on non-calibrated languages or arithmetic.

## Reasoning-budget, weight alignment & agentic orchestration `[G]`

See `references/weight-engineering-and-orchestration.md` for full protocols:
- Thinking-budget caps & shorter-thinking checkpoints: **`1.44–3.26×`** real task wall-time reduction `[L]`.
- Explicit `reasoning_budget_tokens` on auxiliary critic calls: **`10–13×`** critic speedup (`180 s` stall eliminated) `[L]`.
- Exact `edit.pt` inversion + `opens_own_message` budget enforcement: **`+2/12` real-repo solves** and **`0` length cuts** `[L]`.
