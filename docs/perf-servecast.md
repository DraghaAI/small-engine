# ServeCast: analytical serving estimates and measured calibration

ServeCast (arXiv:2611.37708) combines a request lifecycle model with a roofline
iteration model. The core predictor is implemented in `src/engine/servecast.rs`
and remains opt-in. This slice adds conservative configuration adapters,
bounded closed-workload replay, and offline measured-data fitting. It does not
change scheduler defaults or claim GPU performance improvements.

## Iteration-time model

Let $P$ be the parameter count for attention projections and *activated* FFN
transformations, $W=b_wP$, $H=b_wdV$, $C_{KV}=2b_{KV}\ell d_{KV}$, and
$F=F_{spec}(f/f_{spec})$. For the selected prefill/decode batch:

$$T_1=\max\left(\frac WB,\frac{2PM}{\eta_cF}\right),\qquad
T_2=\max\left(\frac HB,\frac{2dVR_h}{\eta_cF}\right),$$

$$T_3=\max\left(\frac{\gamma C_{KV}K}{B},\frac{4d\ell A}{\eta_cF}\right),\qquad
T=T_1+T_2+T_3+\frac{c_0+c_dn_d}{f}.$$

Only $\eta_c,c_0,c_d$ are fitted. Cross-model transfer copies coefficients;
target model terms must be rebuilt. Activated MoE widths replace dense FFN
widths, and CUDA-graph token sizes pad the effective dense token count.

## Closed-workload simulator

`servecast::sim::simulate_closed_workload` accepts a finite request trace,
positive concurrency/chunk-size bounds, a request-count bound, and a hard
iteration bound. It admits up to the bound, batches active prefill chunks, then
runs synchronized pure decode, admitting later requests only when capacity and
the no-pending-decode rule permit. It never silently truncates a workload.

All arrival times are zero. Output length includes the first token emitted at
prefill. TTFT, decode-only TPOT, mean end-to-end latency, elapsed service time,
and output/request throughput are arithmetic predictions from the existing
predictor. This is **not** the paper's full CTMC, an arrival/queueing model, a KV
allocator, or the production scheduler; no wall-clock GPU execution occurs.

`servecast::advisor::estimate_workload` converts a homogeneous workload through
the same simulator so replay and advisor metrics use one schedule.

## AttrDict model adapter and limitations

`servecast::advisor::model_from_attrdict` accepts an HF `config.json`, its
`text_config`, a DraghaEngine `model_cfg.gpt`, or a wrapper containing `gpt`.
It maps conventional dense and uniform-expert MoE shapes. The required CLI
precision supplies actual stored weight/KV bytes; config dtype metadata is not
assumed to prove runtime storage precision.

Unsupported or unmodeled effects include heterogeneous first/dense layers,
non-uniform experts, quantized-resident weight differences, multimodal work,
routing, tensor/expert parallelism, queueing, KV capacity and fragmentation,
and kernel-specific behavior. Such configurations should not be treated as
complete deployment validation.

**MLA fallback:** when `kv_lora_rank`, `q_lora_rank`, or `qk_nope_head_dim` is
present, the adapter uses the explicit full-attention head counts/dimensions.
It does **not** apply latent-cache savings or MLA Q/K/V/projection factoring.
The result is labeled `mla_full_attention_fallback`. It does not claim MLA KV
compression, FlashMLA/DeepMLA kernel fidelity, or latency/throughput accuracy.
Conservative KV sizing applies to decode reads; it does not make un-modeled MLA
projection FLOPs conservative. Integration with a precise MLA predictor is still
needed for MLA deployment guidance.

## Explicit conservative GPU hardware adapter

`hardware_from_sku` performs no discovery. It maps named SKU/configuration,
precision, operating clock, and graph sizes to the core hardware parameters.
Peaks are rounded vendor specifications, not empirical kernel rates. Dense,
non-sparse BF16/FP16 tensor peaks are used for BF16/FP16. True FP32 rates, not
TF32 peaks, are used for FP32. Quantized precisions are not silently promoted to
these tensor peaks.

| Stable SKU | Bandwidth range, TB/s (decimal) | Dense BF16/FP16 range, TFLOP/s | True FP32 range, TFLOP/s | Reference/boost clock |
|---|---:|---:|---:|---:|
| `a100-sxm80` | 1.555–2.039 | 312 | 19.5 | 1.410 GHz |
| `h100-sxm` | 3.000–3.350 | 989 | 67 | 1.830 GHz |
| `h200-sxm` | 4.800 | 989 | 67 | 1.830 GHz |
| `b200-sxm` | 7.700–8.000 | 2200–2250 | 75–80 | 1.965 GHz |
| `rtx-5070-ti` | 0.896 | 87.9 | 43.9 | 2.452 GHz |

The selected sustained roofline input is always the range minimum. These ranges
cover listed SXM/configuration variants only, not PCIe, NVL, or other products.
Rapidly evolving vendor specifications must be checked for the exact target SKU
and board configuration. Reference clocks pair with vendor boost-peak numbers;
clock scaling is an extrapolation. Static peaks exclude observed kernel, memory,
thermal/power, dynamic-clock and interconnect effects. No measured SKU timing is
stored in this table.

Vendor starting points for auditing these specifications include NVIDIA's A100,
H100/H200 and Blackwell data-center GPU product/datasheet pages. They are inputs
to analytical equations, not benchmark results copied into this repository.

## Advisor CLI

```powershell
cargo run --offline --features cuda --example servecast_advisor -- `
  --model examples_pinned\raw-model-qwen4-v4-flash\config.json `
  --gpu h100-sxm --precision bf16 --clock-mhz 1830 `
  --requests 8 --input 2048 --output 256 `
  --prefill-chunk 1024 --max-concurrency 8 --max-iterations 4096 `
  --out prediction.json
```

`--graph-batches 1,2,4,...`, `--eta-c`, `--c0-cycles`, and `--cd-cycles` are
optional analytical inputs. Without a real calibration their defaults are
uncalibrated (`eta_c = 0.75`, residuals zero), not validated choices. The JSON
contains `prediction_only: true`, a no-GPU/no-validation notice, hardware and
MLA limitations, advisor metrics, and complete replay details. It prints the
report and optionally writes it to `--out`; it never claims measured performance.
The workload is homogeneous. Use the simulator API directly for arbitrary traces.

## Calibration from real GPU measurements only

`servecast_calibrate` consumes user-supplied measured iteration durations in
seconds and exact `BatchComposition` entries. It runs **no** GPU job and cannot
cryptographically authenticate provenance: the operator must supply a truthful
run identifier and `--provenance` declaration. There is no synthetic/demo timing
input path, no timing extrapolation, and no filling of absent measurements.
Zero, subnormal-underflow weight, nonfinite, empty-batch or weightless rows are
rejected. At least three training observations are required. Identifiability and
the existing weighted solve determine whether they are sufficient for fitting.

```json
{
  "measurements": [
    {
      "measurement_id": "real-export-run-42-iter-1",
      "source": "operator-supplied profiler export",
      "batch": {
        "prefill_chunks": [
          {"cached_tokens": 0, "chunk_tokens": 512}
        ],
        "decode_requests": []
      },
      "measured_seconds": null,
      "weight": null
    }
  ],
  "holdout": []
}
```

The `null` above is a schema placeholder, **not an accepted sample**. Replace
it with a finite positive measured duration and add sufficient independent real
iterations before running. A decode measurement replaces `prefill_chunks` with
an empty array and supplies `decode_requests` entries. Do not use predicted,
generated, screenshot-derived or placeholder times.

```powershell
cargo run --offline --features cuda --example servecast_calibrate -- `
  --model config.json --gpu h100-sxm --precision bf16 --clock-mhz 1830 `
  --real-gpu-measurements real-gpu-measurements.json `
  --provenance "real fixed-clock profiler export, run 42" `
  --out coefficients.json
```

The model, SKU, storage precision, fixed core clock, graph sizes and exact batch
must match the measurement run. `fit.py` microbench units must be converted first.
Weights default to relative-error $1/T^2$. `fit_measured_iterations` derives
model/branch terms then delegates to the existing branch-fixed `fit_coefficients`;
it does not add iterative branch reassignment. Training weighted MAPE is labeled
as such, and only an explicitly supplied disjoint real holdout produces
`holdout_mape`. Missing holdout is `null`; no general validation claim is made.
A separate `--holdout-measurements` file requires `--holdout-provenance`, must
contain only nonempty `holdout`, and cannot also supply inline holdout.

Pass the exact runtime artifact to the advisor with `--calibration FILE` (or
`--coefficients FILE`). Keep the model config, SKU, precision, clock and graph
ladder exactly matched; these are validated, not inferred from the artifact.
Manual coefficient overrides and an artifact are mutually exclusive. The report
identifies target-calibrated versus `operator_declared` coefficient provenance.

## Opt-in engine runtime and `POST /predict`

`LLMEngine::new` reads ServeCast configuration **after** loading the worker,
profiling the KV cache, and creating the scheduler. No configuration means the
legacy scheduler, measured MTP curve and profiler state remain unchanged.
Analytic configuration never discovers a GPU, changes its clock, runs a CPU
stand-in, or supplies fabricated measurements.

| Environment variable | Meaning |
| --- | --- |
| `DRAGHAENGINE_SERVECAST_CALIB_PATH` | Opt in with a runtime artifact written by `--runtime-out`; an empty value is ignored. |
| `DRAGHAENGINE_SERVECAST_GPU_SKU` | Explicit supported target SKU for that artifact or manual analytical values. |
| `DRAGHAENGINE_SERVECAST_PRECISION` | Uniform resident storage: `bf16`, `fp16`, or `fp32`; default `bf16`. |
| `DRAGHAENGINE_SERVECAST_WEIGHT_PRECISION` | Override weight storage precision independently. |
| `DRAGHAENGINE_SERVECAST_KV_PRECISION` | Override KV element storage precision independently. |
| `DRAGHAENGINE_SERVECAST_CLOCK_MHZ` | Operator-declared fixed operating clock; must match the artifact exactly. |
| `DRAGHAENGINE_SERVECAST_GRAPH_BATCHES` | Optional comma-separated assertion of the actual engine ladder; a mismatch fails startup. |
| `DRAGHAENGINE_SERVECAST_ETA_C` | Manual analytical prediction-only `eta_c`, alternative to a calibration artifact. |
| `DRAGHAENGINE_SERVECAST_C0_CYCLES`, `DRAGHAENGINE_SERVECAST_CD_CYCLES` | Manual residual coefficients, default 0. |
| `DRAGHAENGINE_SERVECAST_CURVE` | Opt in to the predicted MTP curve; off by default. |
| `DRAGHAENGINE_SERVECAST_CURVE_CONTEXT_TOKENS` | Explicit representative context for that curve; default half the engine's runtime maximum sequence length. |
| `DRAGHAENGINE_SERVECAST_ADMISSION_TPOT_MS` | Opt in to a pure-decode interval admission bound; absent disables this gate. |

The actual graph ladder is derived from the engine's `CudaGraphRunner`
(`batch_sizes`, or empty when `DRAGHAENGINE_ENFORCE_EAGER=1`). Model parameters
are adapted from the loaded engine config (with shared-expert width defaulting to
`moe_intermediate_size` when omitted). Weight/KV precision must be declared
separately because config dtype metadata does not prove runtime storage or MLA
compression. SKU peaks and clocks are declarations, not hardware validation.

Scheduling and MTP activation require all of:

* an exact model and hardware match, including weight/KV storage bytes,
  reference and operating clocks, and graph ladder;
* a target-coefficient artifact with consistent training/held-out quality,
  a nonempty held-out set, and measured held-out iteration MAPE strictly below
  15%;
* for admission, at least 25% KV headroom at activation (current usage no
  higher than 75%, preserving the existing 90% hard prefill watermark).

Transferred or manual/`operator_declared` coefficients are never scheduling
eligible. Missing/stale artifact identity fails closed at construction. Missing
or inadequate quality leaves requested hooks inactive with a visible rejection
reason. The curve validator is shared with `MTPVarlen`, and predicted admission
checks current usage on every prefill attempt. The existing drift observer
uses this same predictor with actual scheduled prefill/decode batches;
after 200 observations and EWMA relative error above 25%, it disables hooks and
restores the measured curve, retaining prediction-only advice. End-to-end
runtime and performance acceptance remain GPU-blocked.

Set the existing `DRAGHAENGINE_PROFILE_HTTP_ENABLE=1` to serve the profile server's
`POST /predict` as well, or run `examples/genai_perf_server` which exposes
`POST /predict` on its HTTP port using the same shared `ServeCastHttpState`.
The engine starts the profile server at construction and processes profiling
requests at its step cadence. `/predict` does not bind a port when no
configuration is enabled (returning 404 on `genai_perf_server`). Its immutable
state is shared independently of the profiler state machine. Example:

```powershell
curl -X POST http://127.0.0.1:6070/predict `
  -H "Content-Type: application/json" `
  -d '{"requests":8,"input_tokens":2048,"output_tokens":256,"prefill_chunk_tokens":1024}'
```

The request accepts only `WorkloadShape` JSON (no query parameters); cached
prefix and mixed decode count are optional as documented by that type. Empty,
malformed, zero/oversized work, unsupported mixed batching, and failed
prediction return 400. Missing configuration returns 404 and a non-POST returns
405. Requests are capped at 64 KiB. Work is bounded by host address space and
overflow/production replay checks, rather than a silent workload truncation.

A successful response has `prediction` as the advisor result,
`timing_breakdown` entries for the first prefill and final iteration, explicit
model/hardware/timing fields, coefficient source, held-out iteration MAPE,
calibration path, requested-hook activation and rejection notices. `kv_capacity`
contains configured blocks, tokens per block, their token product, and full-
attention bytes derived from the declared model shape. This is configured
capacity, **not current free cache space or a fragmentation/MLA-capacity
model**. No success response claims measured throughput or a speedup.

## Validation and remaining integration

Only compilation was evaluated on the development host:

```powershell
cargo check --offline --features cuda
```

No CPU tests or CPU benchmarks were run; runtime validation remains **GPU-only**.
Compile success is not GPU correctness or performance validation. On the real
GPU, calibrate and compare predicted vs measured throughput, TTFT and TPOT across
the same GenAI-Perf input/output/concurrency grid, then assess replay and drift.
Configuration, coefficient/artifact loading, prediction HTTP composition, and
compile-time hook integration are delivered. Actual scheduling/MTP/drift
acceptance and performance validation remain pending suitable GPU resources.
An earlier concurrent external FastMM edit temporarily blocked the full check;
it was left to its owner and a subsequent full command completed cleanly.

### Delivery file surgery and checks

* `src/engine/servecast/runtime.rs`: typed target configuration, exact artifact
  identity/quality checks, hook activation metadata, shared prediction replies,
  and pure configuration/artifact/HTTP policy tests.
* `src/engine/servecast.rs`: explicit `operator_declared` coefficient
  provenance; existing prediction equations are unchanged.
* `src/engine/servecast/fit.rs`: validation for loaded training-quality metadata.
* `src/environ.rs`: strict opt-in ServeCast precision, SKU, clock, graph,
  coefficient and curve-context parsing plus environment-test restoration.
* `src/engine/llm_engine.rs`: runtime construction after scheduler/KV setup,
  shared immutable-advice state, profile-server startup/step, capacity metadata,
  and synchronized drift-to-prediction-only fallback.
* `src/engine/scheduler.rs`: typed target-quality/TPOT/KV-headroom admission
  activation and occupancy checks; legacy policy remains the default.
* `src/engine/mtp_varlen.rs`: shared predicted-curve validation and focused
  non-GPU activation-policy tests.
* `src/engine/profile_server.rs`: bounded `POST /predict`, read-only runtime
  integration and route tests; existing profiling behavior stays intact.
* `examples/servecast_advisor.rs`: validated artifact loading and provenance;
  `examples/servecast_calibrate.rs`: documented `--runtime-out`.

Formatting and compile-only checks succeeded:

```powershell
cargo fmt -- src/engine/servecast.rs src/engine/servecast/runtime.rs src/engine/profile_server.rs src/engine/llm_engine.rs src/engine/scheduler.rs src/engine/mtp_varlen.rs src/environ.rs examples/servecast_advisor.rs examples/servecast_calibrate.rs
cargo check --offline --features cuda
cargo check --offline --features cuda --example servecast_advisor --example servecast_calibrate
cargo test --offline --features cuda --lib engine::servecast::runtime::tests --no-run
cargo test --offline --features cuda --lib engine::profile_server::tests::predict_uses_same_configured_runtime_and_handles_errors --no-run
cargo test --offline --features cuda --lib engine::mtp_varlen::tests::predicted_curve_quality_and_shape_are_validated_before_activation --no-run
```

No CPU runtime tests, GPU stand-ins, synthetic timings, or benchmarks were
executed. There is no matching real target artifact held-out GPU replay on
this host, so CAST-004 runtime acceptance and CAST-003 measurements remain open.
