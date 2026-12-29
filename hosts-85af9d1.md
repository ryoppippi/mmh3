# Fresh image and video generation on an M5 Max

[All 72 timings](hosts-85af9d1.csv) compare the original [Rust command at 63594b5](https://github.com/mmh3-org/mmh3/commit/63594b5070ac7a83403418362c759aab006e207f) with [Rust and Blood at 85af9d1](https://github.com/ryoppippi/mmh3/commit/85af9d15ab94839c32f7af5323b9de53b5d9ba31). The latter includes the planar QKV split and precedes the distributed worker and optional video draft changes. Both hosts use the same Metal matrix kernels.

Each entry is the median in seconds for six fresh processes. The timer covers launch, text encoding, model loading, generation and writing the output. Lock waits and output checks are outside the timer. Speedup divides the original median by the corresponding new median.

| Case | Original | Rust | Blood | Rust speedup | Blood speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| pi-H3 DWD, 640 × 384, 73 frames | 22.527 | 12.701 | 12.142 | 1.77× | 1.86× |
| pi-H3 dense, 640 × 384, 73 frames | 24.752 | 16.962 | 14.815 | 1.46× | 1.67× |
| Six steps, 2048 × 2048 | 30.438 | 23.227 | 22.190 | 1.31× | 1.37× |
| PDMD with latent upscaling, 2048 × 2048 | 16.681 | 10.429 | 9.189 | 1.60× | 1.82× |

All 72 runs matched the original command for the same input. FFmpeg decoded each PNG to RGB24, and each NUT file to raw frames and float32 PCM. The [hash check](https://github.com/ryoppippi/mmh3/blob/85af9d15ab94839c32f7af5323b9de53b5d9ba31/tools/benchmark_seeds.py) compares SHA-256 separately for each stream. The [first](paired-hosts.csv), [second](hosts-a2159c6.csv) and current sets agree on the arguments, order and output digests across all 216 rows. Each set uses one seed and one prompt per medium.

## Reproduction

Build for Metal on Apple silicon with Xcode, using Rust release builds with the server feature and Blood 0.0.25. Install the same INT8 weights, patches and upscaler in `models`. Use FFmpeg for video. Set `MMH3_READ_WORKERS=8`, `MMH3_NOCACHE=1` and `MMH3_USE_PAGE_CACHE=0`. Run in ascending `run` order. Pass the shell-split `arguments` column to the executable for that row and give each output its own directory. The commands fix seed 1, the prompt and the sampling settings. Each case covers the six possible execution orders once. Every row records the source revision and binary digest.

A shared lock kept cooperating benchmarks apart. Other applications were active. CPU usage outside the process ranged from 5.27% to 67.55%. Per-run mean GPU frequency ranged from 545 to 1,593 MHz when GPU activity exceeded 80%. The sensor interval was 250 ms. Other GPU clients accumulated more than 10% of elapsed time in 17 runs. All 17 stay in the table.

The harness detected another mmh3 process during the sixth Blood PDMD run. The [original observation](hosts-85af9d1-overlap.csv) took 20.430 s. Its replacement at row 69 took 28.466 s with the same binary and decoded pixels. The replacement is the only retimed entry.

## Sensitivity to load

Applying the benchmark tool's default load limits to whole three-process groups leaves 12 of 24 groups. Each invocation must have at most 50% other CPU use, 64 MiB of swap traffic and 10% other GPU time. The spread of other CPU use within a group must be at most 10 percentage points. Here the speedup is the median of the original time divided by the candidate time **within each retained group**.

| Case | Passes retained | Rust | Blood |
| --- | --- | ---: | ---: |
| DWD | 1, 2, 3, 4 | 1.75× | 1.94× |
| Dense | 3, 4, 5 | 1.32× | 1.50× |
| Six steps | 1, 4 | 1.27× | 1.44× |
| PDMD | 1, 2, 5 | 1.74× | 1.95× |

The small subsets lose the balance of execution orders. The original DWD command itself took 14.200 s, 13.514 s and 22.527 s across the three sets. Compare within a set. The timings include differences in host scheduling, loading and device work, so they cannot isolate the effect of changing programming language.
