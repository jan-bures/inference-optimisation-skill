# Measurement methodology

Most "wins" and "regressions" in inference tuning are measurement errors. In every case below, a check like this changed a conclusion.

## Counting

- **Count tokens with the tokenizer or the server's usage stats, not streamed chunks.** With speculative decoding, engines emit several tokens per SSE chunk; counting chunks under-reported MTP decode. Use `stream_options: {include_usage: true}` or `continuous_usage_stats`, or re-tokenize the output.
- **Size prompts with the real tokenizer.** "Random word" documents were ~3.5 tokens per word, not ~1.3–1.9, so nominal "32K/128K" cells were really 58K/232K.
- **Build prompts before the clock starts.** Make them unique per run, with a random prefix, so prefix caching cannot hit, unless you are measuring cache hits deliberately.
- **Decode tok/s:** completion tokens after the first token ÷ time since the first token.
- **Prefill tok/s:** prompt tokens ÷ TTFT on a cold, unique prompt. Report cold and warm (cache-hit) separately; never publish a cache-hit prefill as prefill.
- **Concurrent throughput (cN):** total completion tokens across N streams ÷ wall time from first start to last finish. Per-stream sums overstate it when streams don't overlap. Verify the server actually ran N at once (`max_running`, state slots).

## Noise

- Expect ±5–10% run-to-run. Sources include:
  - thermals and clocks;
  - power source (a laptop on battery or a balanced profile ran 8–10% slower);
  - background CPU load (a laptop RTX 4080 went 107 → 75 tok/s under light CPU load);
  - prompt content, because acceptance depends on text type.
- Take ≥6 decode samples and use the median. Use a fixed, seeded prompt panel; random prompts moved acceptance from 2.4 to 3.7 and made c1 comparisons pure noise.
- **Interleave runs:** control, candidate, control. Compare a candidate only with its neighbours. Drift over an hour can exceed the effect you are measuring: the same config measured 53.8 and then 49.5 an hour apart.
- **When comparing engines,** run them on the same card on the same day, back to back. Accept "B is faster" only if a bootstrap 95% CI of median(B)/median(A) is above 1.0.
- Discard cold first runs and the first boot after a JIT cache miss (36 vs 90 tok/s on one vLLM boot).
- Microbenchmarks need interleaved min-of-N timing; clock ramp-up made one kernel look 2.5× slower than it was.

## Speculative decoding specifics

- Judge per-step time (ms per verify step) and accepted length separately. tok/s = a ÷ step_time.
- Higher acceptance can be slower: a 7-token draft accepted 3.26 vs MTP's 2.85, yet ran 11–14% slower.
- Acceptance counters may only update on request completion, so a short window sees a biased sample. Probe whole requests.
- Acceptance depends on content and temperature. Code and greedy decoding draft far better than sampled prose. Report the panel, temperature and thinking mode with every number.
- A greedy equivalence check (spec on vs off) can diverge because of numerics: different kernels for M=1 vs M=k rows. Compare logits at the divergence point before calling it a bug. A top-2 tie of 0.016 nats is not a bug.

## Long context

- A fixed decode window can end inside a long prefill. Use a dedicated long-context run: a cold request, then a warm same-document request.
- Retrieval needles (3 random codes at different depths, answered exactly) prove the whole context works. Speed alone doesn't.

## Output sanity

- Flag looping output (repeated shingles), failed requests, an idle GPU (<60% busy in the window), prefill inside the decode window, and KV-bound admission. A 117 tok/s "record" was a model emitting a numbered list in a loop.

## Memory

- On unified memory (Apple, Intel/AMD iGPU, GB10/Spark-class), GPU allocations bypass cgroup accounting. A MemAvailable delta showed 14 GiB where the real footprint was 29.4 GiB.
- Sum driver residency (Linux DRM: `drm-resident-*` in `/proc/<pid>/fdinfo`, deduplicated by `drm-client-id`) plus cgroup `anon`.
- Track the peak with a ~1–5 s sampler, and kill the run at the cap.

## Profiling

- Profile with graphs off to get a per-kernel breakdown, but remember that graphs change launch overhead. Time the graph replay itself for the real step time.
- Profile prefill by stage (GEMM, attention, MoE, linear attention, norms/Hadamards) before picking the next lever.
- Debug builds that remove work (e.g. skipping dequantization) change code generation, so they are not valid lower bounds.
- Read the ISA or assembly when a kernel is "at the limit". Register-region moves, spills and serialized tails hide there.

## Controlling `T=1.0` speculative-decoding trajectory variance `[L]`

At `T > 0`, different sampled token trajectories cause huge swings in speculative draft acceptance — large enough to invert an engine A/B verdict:
- **Measured case:** Comparing `Splash 1.7.4` vs `Super-Splash 1.7.3` on `Inkling-2-Mini-Honed` NVFP4 (`DFlash2`, `c=2`), raw `T=1.0` runs made `1.7.4` look **`-25.4%` slower** (`171.7` vs `230.2 tok/s`). Re-running under identical **`T=0.0` greedy** trajectories flipped the verdict completely: `1.7.4` was **`+8.1–8.2%` faster** (`169.7–169.9` vs `157.0 tok/s`, `6.03 s` vs `6.52 s`) and booted `2.1×` faster (`5.56–6.84 s` vs `11.81 s`).
- **Rule:** Gate every engine, kernel, and speculative-decoding change on **both** greedy `T=0.0` (`bench.py --greedy-ab`) and target `T`.

## Real-denominator agentic metrics

Raw thinking-off `tok/s` misses the dominant drivers of real user latency. For coding/agentic workloads, always report:
- **Task solve rate** (with honest sample size and paired uncertainty — e.g. `22/24` has a `74–98%` Wilson 95% CI; small suites only detect large effects);
- **Wall time per solved task** and **total completion tokens per solved task**;
- **Reasoning-token share** (`reasoning_tokens / completion_tokens`);
- **Prefix-cache hit ratio** (`cached_tokens / prompt_tokens`) and warm follow-up TTFT;
- **Reliability failure counts:** `finish_reason == "length"` (`LEN_CUT`) cutoffs, malformed tool calls, and incomplete streams.

## Tiered recursive evaluation (`quick → standard → full`)

Avoid wasting hours of GPU time on candidates that already lose on a fast multi-axis check, and avoid overfitting to any single small benchmark:
1. **Start at `quick` (~25–45 min):** combine a hard, non-saturated real-repo subset (`6` tasks) with fast public leaderboard slices (e.g. `SciCode` validation 15, `Terminal-Bench` sample 10, `FeatureBench Lite` 5-task slice). Stop early on clear losses.
2. **Escalate to `standard` only on close/tied scores:** pass `--escalate-from <quick_run_dir>` so already-completed tasks are reused/skipped (`0s` re-run) while running the net-new tasks (e.g. `SciCode` test 65, `Terminal-Bench 2.1` 32, remaining 25 `FeatureBench Lite` tasks).
3. **Escalate to `full` only if still tied:** reuse all `standard` results and add full `Terminal-Bench@2.0` (89) and `SWE-bench Pro V2 HARD-51` (51).
4. **Anti-overfitting:** every optimization must be 100% general — never special-case benchmark task names, repos, or hidden assertions.

## Zero-secret evaluation isolation

When Docker-isolated eval harnesses (`Harbor`, `FeatureBench`, `inspect_ai`, custom devboxes) call a remote or local authenticated inference gateway:
- Run a local loopback proxy (`127.0.0.1:18030`, reachable from Docker via `host.docker.internal:18030`) that relays requests over SSH to the inference host.
- Read the gateway API key **only inside the inference-host subprocess**, never in eval host `.env` files, TOML configs, or container environments, and redact any accidental echo of the key on the inference host before streaming back.

## Apple Silicon unified-memory accounting

Standard `ps` RSS and Linux cgroups do not apply on macOS Metal:
- Verify the wired GPU ceiling (`sysctl iogpu.wired_limit_mb`, e.g. `59392` on 64 GB) before every run.
- Track `vm_stat` wired pages, **swapouts (must stay `0` under load)**, `footprint`, and engine-logged Metal allocation peak alongside the `>= 40 GB` free disk floor.
