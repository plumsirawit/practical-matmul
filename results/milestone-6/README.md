# Milestone 6 autoresearch pilot

The pilot uses the existing contiguous, row-major FP32 GEMM contract and the raw Level Zero backend. The two workloads are the ragged `513,257,519` case and the `1024,1024,1024` square. Each starts from its tuned Milestone 4 plan.

The follow-up replays the current plans and vendor baselines on AC power across seven workloads. [AC benchmark](ac-benchmark/README.md)

## Pilot results

The feedback-driven rectangular plan improved resident speed by **5.2–5.5%** in all three matched rounds. It uses three 16-lane subgroups, a 16×1 register tile, a K tile of 16, double-buffered loads, and 256 GRFs. The end-to-end median moved from 134.20 µs to 133.68 µs. Both search passes converged on the same square plan, which was 0.2–0.5% faster than the incumbent across the paired rounds. That difference is too small to establish a practical gain from this pilot. [Matched distributions](pilot/matched.jsonl)

Resident times are microseconds and are the median of three process medians. Each process interleaved methods within a shape, used a fresh evaluator seed, and measured 50 samples after nine warmups. All 231 full-matrix checks passed. The Intel Arc `8086:64a0` ran on battery in the performance profile, with CPU package snapshots of 57–62 °C. [Raw samples and environment records](pilot/matched.jsonl)

| Shape | Prior Level Zero | Adaptive search | Codex follow-up | oneMKL | oneDNN |
| --- | ---: | ---: | ---: | ---: | ---: |
| 513×257×519 | 78.42 | 78.53 | **74.36** | 72.93 | 71.02 |
| 1024³ | 590.70 | 589.52 | 589.52 | 605.10 | 601.86 |

The square replay reused one series for the identical adaptive and follow-up plans. Across the two stages, the evaluator screened 113 candidates including controls. The initial searches took 4.43 and 8.81 seconds, and the recipe passes took 1.30 and 2.46 seconds before final validation. Forty-one screened candidates used grouped traversal, and the frozen winners used the original ordering. [Adaptive rectangular feedback](pilot/adaptive-tails-feedback.jsonl) · [Adaptive square feedback](pilot/adaptive-large-feedback.jsonl) · [Rectangular recipe feedback](pilot/agent-tails-feedback.jsonl) · [Square recipe feedback](pilot/agent-large-feedback.jsonl)

The core suite passed 26 tests and the vendor-enabled suite passed 27. A separate GPU check saved and replayed a grouped-order plan. The one-second deadline test returned an explicit budget failure and left no saved plan. [Core tests](pilot/ctest-core.log) · [Vendor-enabled tests](pilot/ctest-vendors.log) · [Grouped replay and budget checks](pilot/replay-and-deadline.log)

## Search and evaluator

The adaptive C++ policy starts with the saved incumbent and a few fixed tile configurations. It compares each verified candidate with its incumbent in an interleaved preliminary measurement. It samples one-parameter mutations from the four leading configurations and periodically samples the broader space. The evaluation remeasures viable candidates together, then interleaves the shortlisted candidates with the incumbent and naive controls. Winner selection follows the tuning rank among candidates that pass independent validation. [Adaptive search implementation](../../src/autoresearch.cpp) · [Optimizer and evaluator](../../src/optimizer.cpp)

For this pilot, Codex read the tuning feedback from that first pass and wrote 12 follow-up configurations per shape. The rectangular recipes tested nearby subgroup counts and K widths around the spill-free, one-column-per-lane leaders. The square recipes filled gaps around the 32-element prefetch leaders and tried grouped traversal. The fixed kernel now also supports column-first traversal inside row bands, with the last band clipped to preserve coverage. [Rectangular proposals](pilot/agent-tails.recipes) · [Square proposals](pilot/agent-large.recipes) · [Grouped traversal reference](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html)

The proposal interface accepts only the trusted `block_advanced` kernel and the following positional fields. Zero selects the original row-major workgroup order.

```text
block_advanced Y MR NR K SCHEDULE GRF ROW_GROUP
block_advanced 3 16 1 16 pipeline 256 0
```

The parser bounds the number and size of rows and validates all values before GPU use. Proposals cannot specify source paths, compiler options, executable commands, or validation settings. Compiler deadlines, finite queue waits, allocation checks, and candidate limits stay in the evaluator. The pilot relies on trusted in-tree kernels and an operator-controlled build and cache. A deployed external proposer would receive only the recipe and feedback interface. [Input validation checks](pilot/interface-checks.log)

The pilot used a separate evaluator validation seed for each search. `--feedback` exports only tuning stages and their samples, proposals, and parent configurations. Full evaluator records preserve the replay seeds and all acceptance outcomes. The source fingerprint in each record identifies the frozen evaluator and kernel sources used for that run. The source patch uses zero context and applies to `5b1ba63` with `git apply --unidiff-zero`. [Pilot source patch](pilot/source.patch)

## Reproduce

Run from the repository root with the [core build](../../README.md) and the [optional vendor build](../../baselines/README.md). Keep the feedback path distinct from the full evaluator log and saved plan. The pilot used analogous commands for the square and rectangular shapes.

```sh
seed=$(od -An -N8 -tu8 /dev/urandom | tr -d ' ')
./build/gemm tune --adaptive --shape 513,257,519 \
  --incumbent results/milestone-4/tails.plan --max-candidates 40 --budget-seconds 35 \
  --seed 6101 --validation-seed "$seed" --warmups 7 --repeats 30 \
  --save-plan build/adaptive-tails.plan --results build/adaptive-tails.jsonl \
  --feedback build/adaptive-tails-feedback.jsonl

seed=$(od -An -N8 -tu8 /dev/urandom | tr -d ' ')
./build/gemm tune --shape 513,257,519 --recipe-file results/milestone-6/pilot/agent-tails.recipes \
  --incumbent results/milestone-4/tails.plan --max-candidates 14 --budget-seconds 35 \
  --seed 6102 --validation-seed "$seed" --warmups 7 --repeats 30 \
  --save-plan build/agent-tails.plan --results build/agent-tails.jsonl \
  --feedback build/agent-tails-feedback.jsonl
```

```sh
p=results/milestone-6/pilot
seed=$(od -An -N8 -tu8 /dev/urandom | tr -d ' ')
ONEAPI_DEVICE_SELECTOR=level_zero:gpu MKL_VERBOSE=0 ONEDNN_VERBOSE=0 timeout -k 5s 75s \
  ./build-baselines/baselines/gemm-compare --plan results/milestone-4/tails.plan \
  --reference-plan "$p/adaptive-tails.plan" --reference-plan "$p/agent-tails.plan" \
  --require-all --warmups 9 --repeats 50 --seed "$seed" --round 1 --results build/pilot-replay.jsonl
```
