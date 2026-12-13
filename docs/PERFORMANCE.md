# Reproducible performance qualification (Correction 17)

**Physical performance is not yet qualified.** Do not run this campaign until
the exact candidate revision has cleared the numerical, native, serving and
collective safety gates and a disposable GPU reservation has been approved.
No current speedup is claimed. CPU checks validate the offline analysis
contract only.

## Compare one controlled case at a time

Use the exact reviewed vLLM commit
`62d4bc3c7e33b1b6c906e233e6af2d3506c482ca` and the approved ALU source,
native and add-on wheels, model/tokenizer files, ROCm/PyTorch/Triton versions,
GPU topology and firmware/driver. Record the full hashes and receipt of the
numerical acceptance for **that same scope**. Compare the same host wheel in
both arms: stock, guard-only and LDS host variants are distinct builds, not
interchangeable baselines. Do not call platform-compat-only a completely
unmodified upstream deployment. Keep graph and eager, FP16 and GPTQ, TP1/2/4,
XGMI and PCIe results separate; a PCIe experimental route cannot be promoted
because a benchmark is fast. BF16 and unsupported architectures are outside
the initial performance scope.

Record the exact normalized secure serving arguments, environment controls
and arm policies, including the context/token/sequence limits, cache
settings, topology, actual backend/collective route and scheduler behavior.
Retain the existing tuned profile for a qualified production comparison;
qualification-only variants stay in their permitted profile; LDS requires
unquantized models and its matched qualification arms. No reduced
precision, different cache budget, disabling an expensive correctness check,
or unapproved tuning in one arm. Use local synthetic input tokens and
pre-generated, immutable workload/order evidence, not production prompts.
Keep model loading, compilation, warmup and cold start separate from steady
state. Test short/long input, short/long output, single request and bounded
concurrent load as separate reviewed cases. Use the same local authenticated
loopback client, exact token lengths, fixed completion length (ignore EOS),
seed, request schedule and warmups. Verify actual lengths and route on
each arm. Stop on a failed request, OOM, unexpected fallback, numerical
regression, GPU error or unresolved cleanup.

Predeclare at least three paired repetitions in alternating A/B, B/A, A/B
order; prefer an even number of pairs for balance. Restart/reset between
arms under the existing ownership/idle policy. Record all attempts and
failures; no cherry-picking. Record clocks, temperature, power, VRAM,
other GPU clients, startup and compile time, actual graph replay and
collective timing independently, together with raw logs and the sealed
numerical evidence. Re-run a matched scope after any performance change
that changes the binary or dispatch policy.

## Offline comparison

The pinned upstream `vllm bench serve` command supports
`--backend openai --endpoint /v1/completions --save-result --save-detailed`,
`--ignore-eos`, `--temperature 0`, `--num-warmups`, `--seed` and bounded
`--max-concurrency`. Use its local reviewed workload and tokenizer options
and explicit request rate. Retain the exact command and actual request
inventory; a generated dataset seed alone is not a guarantee of identical
token IDs. Use separate result files, not append mode. The detailed result
schema was reviewed against the pinned
[vLLM serve implementation](https://github.com/vllm-project/vllm/blob/62d4bc3c7e33b1b6c906e233e6af2d3506c482ca/vllm/benchmarks/serve.py).
Use the existing secured server launcher and private authorization
mechanism; never copy API keys into manifests or published reports.

Before running, approve a private JSON plan with these fields:

- `schema: 1`, `context`: `alu_commit` (full SHA), `host_commit` (the pinned
  SHA above), `host_variant` (stock, c16.9-rocm-compat-v1 or c16.9-lds-v4),
  `dtype` (float16), `quantization` (none or gptq), `tp`, `graphs` (Boolean),
  `topology` (single, xgmi or pcie), `profile` (qualification or tuned), and
  the 64-hex digests `host_wheel_sha256`, `engine_sha256`, `addon_sha256`,
  `model_fingerprint`, `hardware_fingerprint`, `configuration_sha256`,
  `workload_sha256`, `numerical_evidence_sha256`.
- `case`: ordered `input_lens` (exact integer list), fixed `output_len`
  (at least two), `request_rate` (positive number or string "inf"),
  `burstiness`, `max_concurrency`, `seed`, `warmups`.
- `arms`: reference and candidate objects, each with a distinct `label`
  and `policy_sha256`. Preserve the actual policy files.
- `order`: ["reference","candidate","candidate","reference","reference","candidate"]
  or additional alternating pairs, up to 40 runs.

Keep the result JSON files named run-01.json, run-02.json, etc. next to
a separately approved inventory JSON with `schema: 1`, `plan_sha256` and
`runs`, one object per planned run with exactly `id` (run-01 etc.), `arm`,
`result_sha256` and `review_receipt_sha256` (the independent private
runtime/route/health review receipt). Approve the raw result hashes from
trusted evidence, not a substituted set. The analysis verifies the
approved bytes, order, counts, actual input/output lengths, completion,
model/tokenizer consistency, traffic settings, timing ranges and token
accounting. It recomputes throughput and percentile distributions, and
reports every paired candidate/reference ratio, median and range.

```bash
python -I scripts/compare_benchmark_results.py \
  --plan "$PLAN" --plan-sha256 "$APPROVED_PLAN_SHA" \
  --inventory "$INVENTORY" --inventory-sha256 "$APPROVED_INVENTORY_SHA" \
  --report "$NEW_PRIVATE_REPORT"
```

Higher output/request throughput ratios are better; lower latency ratios
are better. TTFT is end-to-end time to first token, **not** isolated prefill
kernel time. TPOT uses (end-to-end latency minus TTFT)/(output tokens minus
one). Streaming intervals are observed response-chunk intervals, not
necessarily one interval per token; report their count. Report aggregate
output tokens per wall-clock second separately from single-request TPOT.
For prefill-only throughput, per-step decode throughput and collective
latency use separately validated stage instrumentation; do not infer
prefill throughput from TTFT. Report sample counts and ranges; sparse
percentiles are descriptive, not statistically precise tail estimates.
No automatic speedup threshold or numerical tolerance change.

The tool is deliberately offline and outputs analysis-only. Approved hash
identities do not prove runtime origin, actual token content, hardware
reservation, route execution or correctness of the external receipt.
Review those separately. Do not publish private plans, model paths, raw
outputs, hardware fingerprints, logs, or receipts. Public benchmarks must
contain sanitized, reproducible settings and honest limitations.
