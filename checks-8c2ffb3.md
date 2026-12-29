# Output checks on the merged Metal build

We compared [the original command at 63594b5](https://github.com/mmh3-org/mmh3/commit/63594b5070ac7a83403418362c759aab006e207f) with Rust and Blood built from the [tree merged as 8c2ffb3](https://github.com/mmh3-org/mmh3/commit/8c2ffb3a78ebab34ea4f64bdbbbc0575ce1aa068). After the squash merges we verified that the tree on `master` matched the tested tree, `ecfca29ba9e8b6bbc12ab77bc58268d8afc9b10b`. We ran the checks on an Apple M5 Max.

The [42 records](parity-8c2ffb3.csv) cover seven cases, two seeds and three executables. We decoded all 42 outputs, including saved controls, checked each against its recorded SHA-256 digest and compared the streams by input. Changing the seed changed the picture in every case. In the CSV, `Original` is the pre-merge Rust CLI. `Rust` and `Blood` name the two implementations in the merged tree.

| Generation | Size | Result for both seeds |
| --- | --- | --- |
| pi-H3 DWD, two steps | 640 × 384, 73 frames | Identical raw frames and PCM |
| pi-H3 dense attention and video VAE | 640 × 384, 73 frames | Identical raw frames and PCM |
| pi-H3 DWD with routed Sol attention | 1024 × 640, 73 frames | Identical raw frames and PCM |
| FastH3 VSA, four steps | 672 × 384, 73 frames | Identical raw frames and PCM |
| Six-step image | 2048 × 2048 | Identical RGB pixels |
| PDMD image with latent upscaling | 2048 × 2048 | Identical RGB pixels |
| Native MP4 with pi-H3 DWD | 640 × 384, 73 frames | Identical decoded video and picture timing. Rust also matched the original AAC decode. Blood used a different AAC encoder. |

For seed 1, the PNG files written by the merged Rust build also match the existing [six-step image](alba-2048.png) and [PDMD image](alba-upscaled.png) byte for byte.

## What matched in MP4

All three executables presented the same 73 pictures at 24 fps, starting at zero. We compared presentation and decoding times as rational seconds because the MP4 tracks use different time bases. The H.264 parameters and coded pictures matched. All streams used limited-range BT.709 with centred chroma. The only changed H.264 unit for each new executable was a user-data SEI message in the first packet. MP4 files can therefore differ even with identical pictures.

The [codec measurements](mp4-8c2ffb3.csv) compare the decoded MP4 with the lossless output generated from the same prompt, seed and settings. FFmpeg's PSNR filter compares all 73 frames in YUV 4:2:0, using the raw output as the reference. This measures the effect of H.264 encoding. The SHA-256 comparisons use decoded frames from each executable.

The raw output had 97,600 samples per channel. All three MP4 files for each seed decoded to 97,333 samples per channel at 32 kHz, the nearest whole sample count for 73 frames at 24 fps. The first AAC packet started 1,024 samples before zero for the original CLI and Rust, and 2,112 samples before zero for Blood. All tracks began playback at zero. We compared the shared interval starting at the first decoded sample. The audio signal-to-noise ratio uses the total energy across both channels. Level change is the decoded energy relative to the same interval in the raw signal. These measurements describe two clips and do not rate perceptual quality.

The [Rust writer](https://github.com/mmh3-org/mmh3/blob/8c2ffb3a78ebab34ea4f64bdbbbc0575ce1aa068/crates/mmh3-output/src/aac.rs) uses `rusty_aac`. The [Blood output adapter](https://github.com/mmh3-org/mmh3/blob/8c2ffb3a78ebab34ea4f64bdbbbc0575ce1aa068/blood/engine/models/h3codec/macos/Output.swift) uses AVFoundation. Both request 192 kbit/s. Against the corresponding raw PCM, Rust and the original CLI measured 21.06 dB and 18.14 dB for seeds 1 and 2. Blood measured 33.13 dB and 30.84 dB. These SNR values compare each codec with its input. The raw model output matched across all three executables.

## Reproduction

Build Rust in release mode with Metal and the server feature, and use Blood 0.0.25 to build the Metal target. Install the INT8 checkpoints, adapters and upscaler under `models`. Set `MMH3_READ_WORKERS=8`, `MMH3_NOCACHE=1` and `MMH3_USE_PAGE_CACHE=0`. From the repository root, pass each row's shell-split `arguments` to the corresponding executable. Change the output path for each run to keep the files separate.

Hash the decoded streams with [the benchmark helper](https://github.com/mmh3-org/mmh3/blob/8c2ffb3a78ebab34ea4f64bdbbbc0575ce1aa068/tools/benchmark_seeds.py). For PNG it reads RGB24. For video it reads the original pixel format and stereo float32 little-endian PCM.

These runs check the output on one Mac. They do not establish equality on CUDA, on other devices or for arbitrary settings. The checks reused controls from different stages, so we did not compare elapsed time here.

The [timing comparison at 85af9d1](hosts-85af9d1.md#sensitivity-to-load) used a separate set of interleaved runs. Even among the four DWD groups with similar background load, the [per-group ratios](hosts-85af9d1.csv) ranged from 1.33× to 2.40× for Rust and 1.19× to 2.17× for Blood. One retained dense run was slightly slower in Rust (0.98×). These are measurements of the complete implementations on a shared machine.

## Other checks on this tree

- Rust on macOS passed 343 tests with Metal and server support. We ran all 23 ignored cases separately, including two release-mode timing probes. The union covered 366 distinct tests across the test binaries. The server-only build passed another run of 68 tests.
- Blood 0.0.25 passed 401 tests, then two worker test groups of six and four. The build check covered 75 operation signatures.
- The Linux ARM64 build with CUDA 12.8 passed 82 library tests without a GPU. The separate server build passed 63. We did not measure NVIDIA inference or a physical link between two machines.
