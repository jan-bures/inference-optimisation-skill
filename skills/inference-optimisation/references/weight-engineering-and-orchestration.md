# Weight Engineering, Reasoning Budgets & KV-Cache-Safe Agentic Orchestration

Raw `tok/s` is only half of real-world throughput. In real multi-turn coding agents, **total solve time = (reasoning + action tokens per turn) × turns ÷ effective tok/s**, and solve rate depends heavily on weight-manifold integrity, thinking-budget enforcement, and whether orchestration preserves the KV prefix cache. All `[L]` measurements below were verified empirically on 64 GB Apple Silicon hardware against a 12-repo real-world coding-agent suite.

---

## 1. Quantization, Weight Surgery & LoRA Base Alignment

### Exact inversion of directional abliteration (`edit.pt`) before LoRA merge `[L]`
Merging a stock-trained LoRA onto a directionally abliterated ("uncensored") checkpoint silently corrupts the manifold whenever the abliteration norm dwarfs the LoRA norm.

- **Measured case:** An abliterated `Inkling-2-Mini` checkpoint modified only `attn.wo_ud` on layers `4–23` via rank-2 projection `W' = (I - s Q Q^T) W` (`Q^T Q = I_2`, `s = 4.0` on layers `4, 5, 18–23`, `s = 2.5` on looped core layers `6–17`, `s_mlp = 0`).
- **Magnitude of mismatch:** `max_inv_delta_l2 = 5.7237` — **`57×` larger** than the target harness-adapted LoRA (`~0.10` L2 norm)!
- **Exact zero-download fix:** Because `Q^T Q = I_2` and `(I - s Q Q^T)` has closed-form inverse `(I + s/(1 - s) Q Q^T)` for `s != 1`, apply the inverse in FP32 and cast back to BF16 on an APFS Copy-on-Write clone (`cp -cR` / Btrfs reflink):
  - Recovers exact stock weights to **`max_inv_roundtrip_bf16_err = 0.0` ULP** in **`0.43–1.22 s`** with zero weight re-download and minimal delta disk (`~0.9 GiB` for touched shards).
  - Merging the stock-trained LoRA (`scale=2.0`) onto the inverted exact stock base — combined with the thinking-budget fix below — flipped **`+2/12` real-repo solves (`5/12 → 7/12`)** `[L]`.

### BF16 ULP survival audit & stochastic rounding `[L]`
When merging small-norm RL/GRPO LoRAs into BF16 or low-bit quantized (`NVFP4`/`MXFP8`) checkpoints, standard round-to-nearest can erase subtle updates under the BF16 ULP floor.

- **Always audit post-merge survival:** compute `% elements changed` and `rms_post_bf16 / rms_fp32`. Healthy merges land around `~40–56%` elements changed and `~1.01–1.03` RMS survival (e.g. `41.62%` / `1.0107` on a verified stock-aligned RL LoRA merge); `< 15%` flags BF16 washout.
- **Use stochastic (dithered) rounding** (`--rounding stochastic`) when merging adapters into quantized MoE weights. On a 26B NVFP4 MoE (`Honed`), clean stochastic merge yielded `213.3 tok/s` short (`+49.1%`), `284.2 tok/s` `c=2` (`+29.9%`), and **`1.14–2.36×` faster** clean agent passes `[L]`.
- **Use CoW cloning (`cp -cR` on APFS, `cp --reflink=auto` on Btrfs/XFS)** so untouched weight shards consume `0` extra disk space.

### Quantization-manifold co-adaptation (negative result — do not transplant across grids) `[L]`
- **Experiment:** Grafted 300 `Q8_0` attention/SSM/shared-expert tensors (`2.88 GiB`) from a `TQ1_0`-trained model (`Signal-2`) onto a `TQ2_0` base (`Gyro-M v2`) — even though both shared identical 48-layer Hadamard signs and `0.00000` router delta.
- **Deceptive smoke test:** Every smoke check passed coherently (`134.7–141.6 tok/s`, exact math, long-context needle, tool JSON).
- **Real-task verdict:** Regressed real-repo coding solves from **`8/12 → 6/12` at `1.0×`** and **`1/4` at `α=0.45`** because the `Q8_0` norms/projections were co-adapted to the `TQ1_0` quantization noise manifold, not `TQ2_0`.
- **Rule:** Use natively co-adapted checkpoints (`Signal-2-Gyro-M-TQ2_0`) and **never trust micro-smoke tests to validate cross-quant weight grafts**.

### GGUF integrity & security gate `[L]`
Run `gguf-radar` / `verify_gguf.py` on every third-party GGUF before loading:
- Require **`template=0`** (no Jinja SSTI/shell injection), **`eof_overlay=0`** (no trailing appended payload), and **`neg_zero_scales=0`** (no corrupted quantization scale NaNs).
- Inspect `dead_blocks` against known benign quant padding (e.g. `800` benign `Q8_0` padding blocks in `TQ2_0` Flash-Next checkpoints).

---

## 2. Reasoning-Budget & Effort Control

Reasoning token count is frequently the **#1 determinant of wall time per solved task** — larger than most kernel optimizations.

- **Empirical leverage `[L]`:** On a 6-task coding suite, `94%` of all generated tokens (`24,453 / 25,946`) were `<think>` tokens. Adding a `1,024`-token thinking cap cut total wall time **`3.26×`** (`246 s → 74.7 s`) while *raising* solves from **`5/6 → 6/6`**. Switching to a shorter-thinking checkpoint (`Swift 1.5`) delivered **`1.44×`** wall-time speedup.
- **SSD-streamed MoE thinking-cap leverage `[L]`:** On `Hy4-Flash-Sushi-STQ-2.25bpw` (`118 GiB` SSD Engram, ~25–35 tok/s), an `8,192`-token per-turn thinking cap (`medium`) burned 2–4 min/turn and caused widespread wall-clock timeouts (`1/6` `private-hard6`, `21.8%` FeatureBench PASSED with 3/5 tasks holding 18–33 KB patches killed at 900 s). Tightening the thinking cap 4× to **`2,048` tokens/turn** jumped `private-hard6` **`1/6 → 3/6 (+33.3 pts)`**, FeatureBench PASSED **`21.8% → 72.3% (+50.5 pts, 2/5 RESOLVED)`**, Harbor TB **`40% → 50% (+10 pts)`**, and cut `SciCode` time **`1.8×`** (`59.4 m → 33.6 m`) with **`0.0%` quality loss** (`46.7% / 54.0%`), raising the 4-axis composite **`+23.5 pts`** (`31.3% → 54.8%`)!
- **2-bit ternary quant (`TQ2_0`) sampling stability `[L]`:** On `Signal-2-Flash-Next-Gyro-M-TQ2_0`, removing the `T=0.6, top_p=0.95, top_k=20, min_p=0.05` clamp in favor of `T=1.0, top_p=0.95` regressed real-repo wall time **`+33%`** (`34.5 m → 46.2 m`) via rambling/timeouts (`0/6`, NO-PROMOTE). Keep tight `top_k`/`min_p` sampling on ultra-low-bit (`TQ2_0`) checkpoints.
- **External corroboration `[E]`:** `arXiv:2606.00206` (`think_penalty`: `12–23%` shorter CoT, cuts quantized overthinking errors by up to `58%`); `arXiv:2604.10739` (*When More Thinking Hurts*).

### The `opens_own_message` budget-bypass bug `[L]`
- **Bug:** A server frontend checked `if (thinking or (chat_format.opens_own_message and reasoning_effort not in ("none", "off")))` before enforcing `thinking_token_budget`. When a caller sent `effort="none"` or `"off"` to a model whose chat format opens its own reasoning block, the server **skipped the budget cap completely**.
- **Failure mode:** `3/12` real-repo agent tasks ran straight into the `8,192`-token `max_tokens` wall (`finish_reason="length"`, `no_source_change`) on turns 3–7, killing the trajectory.
- **Fix:** Enforce `thinking_token_budget` whenever `thinking or chat_format.opens_own_message`, and apply a gateway-level cap at `effort="none"` (`min(4096, max(512, int(max_tokens * 0.65)))`). Result: **`0` length cuts** across every subsequent run.

### Operational budget rules
1. **Reserve an action tail:** always ensure `thinking_budget <= max_tokens - 1024` so the model never runs out of output tokens mid-tool-call or mid-patch.
2. **Match `reasoning_effort` to the training distribution:** models trained at `effort="none"` (e.g. `PiPreview`) decode faster (`172.7` vs `141.6 tok/s`) and solve more tasks at `off`/`none` than at `medium`, whereas reasoning-RL models (`Honed`, `Gyro-M v2`, `Hy4-Flash`) peak at `medium` and regress from overthinking at `high` (`~6,190` tok/turn).
3. **Normalize client effort params at the gateway:** different engines reject different enums (`Sushi qwen4` returns HTTP `400` for `minimal`; `Hy4` expects `off`/`high`/`max` + `reasoning_budget_tokens`; `GLM` always opens `<think>` so `off` maps to `low` + `budget=0`; `uzu` expects `disabled`; `developer` role must map to `system` on engines that reject it).
4. **Always cap auxiliary critic/rescue calls:** omitting explicit `reasoning_budget_tokens` on an auxiliary critic call on `Sushi` caused `180 s` stalls per call; passing explicit tight caps delivered a **`10–13×` critic speedup** (`360.0 s` end-to-end vs `367.4 s` bare, with zero overhead) `[L]`.

---

## 3. KV-Cache-Safe Agentic Orchestration (`Cortheon v2.5 / v2.6` Patterns)

Test-time compute helps coding agents only when it **adds zero overhead to healthy turns** and **never invalidates the KV prefix cache**.

### Zero-overhead passthrough by default
- Run all normal agentic tool-calling turns and `none`/`low` fast chat at **`B=1` streaming SSE passthrough** (`0` latency overhead).
- **Text-protocol agent passthrough guard `[L]`:** Harnesses like `terminus-2`, `mini_swe_agent`, and `SciCode` send multi-turn/long prompts **without** native OpenAI `tools` schemas. Without an explicit guard, `has_tools=False` accidentally triggers `B=4` consensus (~23× slowdown, `150 s → 6.5 s/turn`, plus JSON parser corruption). Always bypass `B=4` to direct `B=1` passthrough whenever `messages` contains `assistant`/`system`/`developer` roles, `response_format` is set, `temperature == 0`, `max_tokens <= 256`, or total prompt length exceeds `~1,200` chars.
- Reserve multi-branch consensus (`B=3/4`) strictly for short single-turn `medium+` non-tool hard reasoning prompts (verified `0/3 → 3/3` in `17.5–31.0 s` `[L]`).

### Milestone-gated interventions (trigger only when stuck or finishing)
1. **Death-Spiral Rescue:** trigger only on discrete consecutive-failure milestones `n in (3, 6)` (never every turn), with `max_neutral_gap=4` so interleaved `read`/`edit` inspection turns do not reset the streak.
   - **Gotcha:** never include `"Build succeeded."` in passing-test regexes — `.NET` `dotnet test` prints `"Build succeeded."` before failing tests, silently resetting the failure streak!
2. **Turn-Stagnation Rescue:** trigger at `milestones=(22,)` and `force_milestones=(36,)` with capped reasoning (`medium / 1,600` tokens) to break late-turn thrashing.
3. **Pre-Stop Adversarial Critic (max 1 per session, after `>= 4` tool turns, `medium / 2,400` cap):**
   - On streaming responses, buffer SSE chunks *only* until the first `delta.tool_calls` token arrives; flush immediately on tool calls (`0` overhead on 95%+ of turns).
   - When the agent emits a final text stop with no tool calls, audit with a **structured 3-slot PR-review digest** instead of naive backward truncation:
     1. `EXISTING CODEBASE CONTEXT` (early files/requirements read — avoids dropping constraints, echoing `arXiv:2610.31778`),
     2. `ACTUAL REPOSITORY CHANGES` (capture **both** `edit`/`write` tools **and** `bash`-based file edits via regex, because RL coding models perform `95–100%` of file edits via `bash`),
     3. `LATEST VERIFICATION & RECENT TOOL OUTPUTS` (compiler/test failures).
   - If the critic finds a concrete defect, reopen the turn cleanly by appending `[assistant(draft), user(audit_note)]`. Verified to lift hard real-repo solves to **`8/12`** across `Super-Inkling`, `Gyro-M v2` (`7` reopens), and `Hy4-Flash` `[L]`.

### Two non-negotiable KV & slot invariants `[L]`
1. **NEVER mutate `messages[0]` (or any historical prefix message):** inject rescue notes by appending to the **trailing `tool` or `user` message**. Moving rescue injection from `messages[0]` to the trailing turn restored **`38,683 / 38,882` (`99.5%`) KV prefix reuse in `344 ms`** instead of a **`33 s` cold re-prefill** (`~96×` faster).
2. **Match branch count and client concurrency to backend KV slot architecture:**
   - Multi-slot batched engines (`Super-Splash 1.7.4`, `c=4`): use **`branches=3`** for parallel rescue diversity.
   - Single-slot or 2-slot parked-KV engines (`Strata --parallel 1`, `Sushi`): use **serial `branches=1`**. Firing `B=3` parallel critic calls on a 2-slot engine evicts the main session's `40K+` KV cache!
   - **Benchmark / eval client concurrency on single-GPU serialized servers (`capacity=1`) `[L]`:** Running `n_concurrent >= 2` multi-turn coding containers (e.g. Harbor / FeatureBench) against a single-slot server evicts the active KV cache on every alternating turn (`O(T²)` cold prefill) and splits GPU bandwidth across ticking per-task timeouts (`gyro-m-v2` went from `0/5` `TimeExceeded` under `n_concurrent=2` → clean completions on `signal2-gyro-m` 4/5 and `hy4-flash:low` 5/5 under `n_concurrent=1`). Always set `n_concurrent=1` / `max_connections=1` when benchmarking a single-GPU serialized local server.
