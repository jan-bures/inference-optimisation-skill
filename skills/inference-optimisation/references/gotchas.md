# Engine and hardware gotchas

These were found the hard way. Versions matter; re-check on newer releases.

## General

- **A second engine on the same GPU,** or a stray benchmark still running, silently halves results or crashes both. Lock the GPU (`scripts/queue.sh`).
- **Correlate "device lost" crashes with the kernel log before blaming code.** Arc Pro B70 crashes turned out to be PCIe link drops: AER replay timeouts, then link down, 8 times in 3 days. They also spread to other devices on the same root complex.
- **Forced container stops during a long prefill** caused an Intel xe GPU page fault. Always abort, drain, then stop with a timeout.
- **Very large images can crash vision encoders.** Cap the longest edge.
- **Gateway or proxy timeouts** (often 600 s) cut off long-context tests. Test against the engine directly. Retry only on dropped connections, never on timeouts.
- **Shells and agents:** `pkill -f pattern` can kill the shell that runs it, and `pgrep -f` can wait on itself. Kill by PID.
- **Agent restarts** kill child processes. Detach long jobs (`setsid nohup … & disown`) and make them resumable.

## vLLM

- Prefix caching may be off by default for hybrid (SSM/GDN) models. Enable it and check `cached_tokens`.
- On Intel XPU, only `FULL_DECODE_ONLY` graphs worked. Piecewise capture failed with `UR_RESULT_ERROR_OUT_OF_RESOURCES`, and so did dynamic per-batch draft length, which forces piecewise graphs.
- With MTP, streaming sends several tokens per chunk. Use usage stats for token counts.
- mmap loading can be very slow; use `--safetensors-load-strategy eager`.
- On unified memory, `gpu_memory_utilization` is compared against free host RAM, and values near 0.985 are refused.

## SGLang

- **Speculative-decoding acceptance counters** update only when a request finishes.
- **Hybrid models need `--max-mamba-cache-size`** large enough for N requests plus speculative state. Otherwise concurrency silently stays at 1. A value of 4 was too small for even one request with speculation.
- **The XPU backend (0.5.x) had several bugs, patched in a plugin:**
  - verify was greedy-only at any temperature;
  - a stale GDN wrapper;
  - CUDA-only guards on mamba scatter;
  - missing fp8 descale in extend;
  - an fp8 Q cast in decode.
  - Prefill graphs are not supported by the XPU attention backend.
- **`--num-continuous-decode-steps` had no effect** with speculative decoding on.
- **Shared-expert fusion** is only enabled for some backends.
- **Large prefill-graph captures (2,048 tokens) used 6.3 GB and crashed;** capture up to 256–512.

## llama.cpp / GGML

- Quantized KV (q8_0) can be much slower on models with few KV layers.
- MTP/draft support can fall below the no-draft baseline on hard prompts.
- Check work-group sizes in backend kernels: a work-group of 1 in a SYCL copy kernel cost 7.8×.

## ExLlama / TabbyAPI

- On ROCm, HIP graphs leaked until crash. Disabling them was stable at 115.6 tok/s.
- A busy host CPU costs GPU decode on laptops: 107 → 75 tok/s.

## Hardware

- **Intel Xe (Arc), PyTorch XPU:**
  - `torch.topk` segfaulted on wide inputs (above about 2–8K). Use staged top-k or Gumbel-max with `multinomial`.
  - Split-K partial stores need uncached stores plus a clean fence on Xe3.
  - `UR_RESULT_ERROR_OUT_OF_RESOURCES` means too-large or piecewise graphs.
- **Intel integrated GPUs and other unified-memory devices:** GPU memory is invisible to cgroups; see `methodology.md`. Battery and power profiles move results 8–10%.
- **Apple silicon:** bandwidth-poor chips (base M-series) lose with deep speculation. The GPU wired-memory limit (`iogpu.wired_limit_mb`) caps usable memory.
- **NVIDIA Ampere has no FP8 units;** INT4 (AWQ/GPTQ/EXL) wins when bandwidth-bound.
- **Hybrid GDN/SSM state dtype:** fp16 state produced `!!!` garbage on one SGLang XPU build, while another engine stored it in fp16 without issue. Verify output after changing the state dtype.

## Apple Silicon & Metal engines (Splash, Strata, Sushi, MLX, oMLX, TensorFold)

- **Wired limit & disk floor:** set `sysctl iogpu.wired_limit_mb=59392` on 64 GB hosts and maintain `>= 40 GB` free disk to avoid silent macOS swap/APFS thrash.
- **macOS `/usr/sbin/purge` kernel wedge:** after heavy multi-GB weight/file churn on macOS 27.x, `/usr/sbin/purge` can wedge permanently in uninterruptible `U`-state and deadlock model swaps. Never block swaps on `purge`; bound any optional cleanup with a `<= 2 s` timeout.
- **Splash:** `1.7.4` does not yet include open `PR #882` (mid-conversation tool insertion invalidating Inkling prefix cache), `PR #883` (trailing whitespace after JSON tool-call close), or malformed-header deferred JSON tool-call recovery — rebase those Python server patches cleanly. Keep default `--activations bf16` (`auto` saves `~1.3 s` boot with zero decode gain). `Splash` omits `thinking_budget` capabilities in `/v1/models`, so proxies must inject supported efforts explicitly. Raise `--max-cache-disk` from `4GB` to `8GB` on long agent sessions to avoid SSD cache full thrashing.
- **Strata:** `--parallel 3` silently disables Metal DFlash2 (`126–152 → 61 tok/s`); keep `--parallel 1`. Strata Metal already zero-copy wraps the full GGUF (`--expert-cache 96` is optimal; `512` gives `0` gain). Strata's 2-slot parked KV cache evicts the active session if a proxy fires `B=3` parallel rescue calls — use serial `branches=1`. External `noPLE` GGUFs require matching Gyro `PLE` bytes (`iq_pack --compat-bf16`), not mismatched stock/Sushi tables.
- **Sushi:** `Hy4-Flash` forces SSD-only prefix cache (`--prefix-cache-mem off`); omitting `--kv-quant 8` leaves `+30.8%` decode on the table; `qwen4` returns HTTP `400` for `reasoning_effort="minimal"`; `developer` role must be rewritten to `system`; `GLM` always opens `<think>` so `off` needs `effort="low"` + `reasoning_budget_tokens=0`; `v1.8.1` removed `--prefix-cache-entries`.
- **2-bit pruned GGUF repetition-loop cliff:** `GLM-5.3-Flash-Coder-RCO-152E-IQ2_XXS` decoded `58–87 tok/s` with patched Metal DFlash2 yet scored `0/4` on real-repo tasks due to infinite 2-bit repetition loops hitting `8,192` length cutoffs. Always gate aggressive `< 2.5 bpw` quants on multi-turn agent tasks!

## Tool calling, thinking budgets, weight surgery & agentic proxies

- **`opens_own_message` budget bypass:** skipping `thinking_token_budget` when `reasoning_effort in ("none", "off")` causes `8,192`-token `finish_reason="length"` trajectory kills on turns 3–7. Always enforce the budget whenever `thinking or chat_format.opens_own_message`.
- **Uncapped auxiliary critic/rescue calls:** forgetting `reasoning_budget_tokens` on auxiliary calls stalls Sushi backends for `~180 s` per call (`10–13×` slower).
- **Mutating `messages[0]` for rescue injections:** destroys `40K–60K` KV prefix cache (`33 s` cold re-prefill vs `344 ms` trailing-turn append).
- **Merging stock-trained LoRAs onto abliterated (`edit.pt`) weights without exact inversion:** `5.72 L2` (`57×` LoRA-norm) manifold distortion silently degrades solves (`-2/12`).
- **Grafting `Q8_0` tensors across mismatched quant manifolds (`TQ1_0 → TQ2_0`):** passes every smoke test coherently while regressing `-2/12` on real-repo tasks.
- **`"Build succeeded."` in passing-test markers:** resets C#/.NET `dotnet test` failure streaks before tests actually pass.
- **`edit`/`write`-only critic digests (or backward-only truncation):** misses `95–100%` of `bash`-based file edits performed by RL coding models and drops early codebase constraints.
- **Unvetted third-party GGUFs:** can carry Jinja template injection, EOF overlays, or corrupt negative-zero scales — always run `gguf-radar` / `verify_gguf.py` first.
