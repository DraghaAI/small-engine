# DFlash2 greedy promotion gate

On an isolated GPU server start the native target **without the drafter**
(unset `DRAGHAENGINE_DFLASH2_PATH`, omit `--drafter-path`, disable NextN).
Set `DRAGHAENGINE_TRACE_PARITY_TOKENS=1` and redirect stderr to a private file.
The trace exposes generated text; do not enable it for live traffic or timed runs.
The probe expects exclusive access and an unrotated log.

```sh
python scripts/dflash2_greedy_gate.py --url http://127.0.0.1:8102 \
  --model Qwen4-35B-A3B-FP8 --suite /content/agentic_bench/agentic_suite.jsonl.gz \
  --log nospec.log --out nospec.json
```

Repeat on a fresh identical no-spec server with `--reference nospec.json` to
measure baseline repeatability. Then add the drafter, restart and repeat with
the candidate log and a separate output file. Keep the model, quantization,
budget, template and request order unchanged. Any difference fails the gate,
including different raw reasoning tokens, tool names/arguments or stop reason.
This is a rejection test, not a proof of quality: even after passing, repeat
on longer contexts, concurrent requests, and the full tool suite before promotion.
