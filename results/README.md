# Measured results

Runs took place on 9 December 2026 at about 04:38–04:51 CET. The final Release tests passed **8 of 8**, including seven GPU tests. The naive kernel passed all smoke and quick shapes. The 8×8, 16×16, and 32×32 tiled kernels each passed every smoke and quick shape at unroll 4. Both unroll settings passed the tuning screen across all quick shapes. The CPU self-test also passed under AddressSanitizer, UndefinedBehaviorSanitizer, and LeakSanitizer outside the workspace sandbox. [Final Release and GPU logs](milestone-2.log) · [Naive raw data](milestone-1.jsonl) · [Tiled raw data](milestone-2-tiled-quick.jsonl) · [Sanitizer results](milestone-2-faults.log)

## Hardware and build

| Property | Observed |
| --- | --- |
| Operating system and kernel | CachyOS x86-64, `7.3.7-2-cachyos` |
| GPU | Intel(R) Arc(TM) Graphics, integrated, `8086:64a0` revision `04`, `xe`, `/dev/dri/renderD128` |
| Device UUID and IP | `8680a064040000000002000000000000`, `83951620` (`20.4.4`) |
| Level Zero | Loader and headers `1.34.0-1`, GPU API `1.18`, driver version field `17014020` |
| Offline compiler | `ocloc 26.40.40196`, Intel compute runtime package `26.40.40196.8-1.1`, IGC package `1:2.42.6-1.1` |
| C++ build | GCC `16.2.1 20261122`, CMake `4.5.1`, Release |
| Dispatch and memory limits | Compute queue ordinal 0, index 0. Subgroups 16 and 32. Max workgroup 1,024 work-items and SLM 128 KiB. One DDR heap and a reported single-allocation limit of 30,641,008,640 bytes. |
| Timestamps | 19.2 MHz, 64 kernel timestamp bits. Vector-add context times were 2.7–3.5 µs in the final run. |

These are integrated-memory measurements. Host and GPU share system memory bandwidth. AC was online, the battery reported Full, and the ACPI platform profile was `performance`. The GPU sysfs profile was `base`, with reported limits of 800–1,950 MHz. The one-minute load average at the start of the irregular-shape experiments was 3.01 and 3.17, and the package thermal reading was 72 °C and 71 °C. These are snapshots, and the machine was not confirmed idle. [Raw environment and device properties](milestone-2-quick-a.jsonl) · [Second run](milestone-2-quick-b.jsonl)

## Two quick-suite tuning runs

Each cell shows the median GPU-resident latency of 30 samples after five warmups. Baselines and finalists were interleaved on the same shape and inputs. The ratio divides the naive median by the chosen plan's median. Both searches selected the same configuration per shape. [Run A JSONL](milestone-2-quick-a.jsonl) · [Run B JSONL](milestone-2-quick-b.jsonl)

| Shape `N×M×P` | Selected plan | A naive → selected, µs | A ratio | B naive → selected, µs | B ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 128×128×128 | Tiled 32×32, unroll 4 | 26.36 → 21.65 | 1.22× | 26.91 → 21.85 | 1.23× |
| 256×256×256 | Tiled 32×32, unroll 4 | 71.84 → 71.66 | 1.00× | 74.29 → 76.95 | 0.97× |
| 512×512×512 | Naive 16×8 | 464.53 → 464.53 | 1.00× | 464.60 → 464.60 | 1.00× |
| 513×257×519 | Tiled 32×32, unroll 4 | 735.22 → 300.04 | 2.45× | 736.84 → 302.84 | 2.43× |

The irregular shape showed the largest repeated improvement. At 256³ the finalists were close in tuning, and the chosen tiled kernel was slightly slower than naive in Run B's independent measurement. Both runs selected naive at 512³. The figures characterize these runs on this laptop and do not establish statistical significance or performance against an external BLAS implementation.

For the irregular shape, Run A recorded a 285.68–357.45 µs p10–p90 range, a 352.14 µs end-to-end median, and 456.11 classical-equivalent GFLOP/s using the resident median. Replay of the same saved plan measured 303.25 µs with a populated cache and 292.68 µs with a fresh cache. Both replays passed all seven output checks. Run B reused all 28 candidate binaries and spent 15–244 ms per shape on search. [Saved irregular plan](plans/513,257,519-2026-12-09T03:50:07Z-2515572-10d65212a99ff.plan) · [Warm replay](milestone-2-replay.jsonl) · [Cold replay](milestone-2-replay-cold.jsonl)

## Failure and replay checks

A test compiler shim exercised three failure paths. The optimizer recorded an injected compile exit code 42 and rejected a kernel that left the first output element poisoned. When the shim delayed compilation past a one-second search budget, the optimizer terminated the compile and returned the already screened naive plan after independent validation. Both fallback cases saved the chosen configuration. [Fault log and shim source](milestone-2-faults.log) · [Structured fault results](milestone-2-faults.jsonl)

The first replay exposed a varying driver UUID even when the device UUID, driver version, API version, and hardware IP were identical. Replay now uses those stable fields and the native-kernel compatibility UUID. The raw driver UUID remains in the probe and experiment logs. The older bring-up logs and plans are retained as historical records. Plans using the previous identity format fail the current replay check. [Initial GPU bring-up](milestone-0.log) · [Pre-fix replay record](milestone-2-pre-replay-fix.log) · [Final replay record](milestone-2-replay.jsonl)

## Milestone 3

The external comparison adds Intel oneMKL and oneDNN on the same Arc GPU, using the four saved quick-suite plans. [Milestone 3 findings and raw data](milestone-3.md)

## Milestone 4

Six matched rounds compare the advanced classical kernels with prior Level Zero plans, shared allocations, oneMKL, and oneDNN. [Milestone 4 report](milestone-4/README.md)

## Milestone 5

Matched GPU rounds compare two one-level Strassen schedules with tuned classical GEMM, oneMKL, and oneDNN. The run records also contain device phase timings, scratch use, and structural-zero numerical checks. [Milestone 5 report](milestone-5/README.md)

The follow-up measures seven additional one-level variants and checks structural-zero cancellation in each output quadrant. [Advanced one-level results](milestone-5/advanced/README.md)

## Milestone 6

The pilot combines an adaptive C++ search with feedback-driven Codex proposals. The log includes candidate ancestry, tuning and validation records, saved plans, and matched GPU measurements. [Pilot report](milestone-6/README.md)

## Algorithmic polynomial packing

The finite Pass-derived plans compare two- and four-point coefficient evaluation with direct reduction splits and tuned GEMM. [Polynomial packing report](algo/polynomial-packing/README.md)
