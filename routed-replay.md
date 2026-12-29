# Reproduce the sparse FP16 attention measurements

Use an Apple M5 Max, Xcode with Metal 4 and a clone containing the two revisions below. The [kernel probe](routed-pairs.swift) uses synthetic queries, deterministic route lists, 128 values per head and safe Metal maths. The [dispatch probe](routed-runtime.swift) calls the shared runtime. Neither needs a checkpoint. Save both files in a directory, set `probes` to its absolute path and run the commands in Bash.

```bash
set -eo pipefail
: "${probes:?Set probes to the directory with the Swift files}"
scratch=$(mktemp -d)
before=95c77461f0c07f5182d9b60faf271de8495cf349
after=1b496500b92e4a982cb9e2b37bf216fc9d06ee74
for rev in "$before" "$after"
do
    git show "$rev:crates/mmh3-metal/kernels/matmul.metal" > "$scratch/$rev.metal"
    git show "$rev:crates/mmh3-metal/native/runtime.swift" > "$scratch/$rev.swift"
    xcrun swiftc -O -parse-as-library "$scratch/$rev.swift" "$probes/routed-runtime.swift" -o "$scratch/$rev"
done
git show "$after:crates/mmh3-metal/kernels/ops.metal" > "$scratch/ops.metal"
xcrun swiftc -O "$probes/routed-pairs.swift" -o "$scratch/pairs"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 4 1,15,16,17,31,32,33,47,48,49,63,64,65,95,96,97,127,128,129,191,192,193,257 4 sol 33 > "$scratch/ends.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 4 1,15,16,17,31,32,33,47,48,49,63,64,65,95,96,97,127,128,129,191,192,193,257 4 gated 60 > "$scratch/gates.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 12 1090,4162,5571,6053 56 sol 16 > "$scratch/sol.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 12 1090,4162,5571,6053 56 vsa 25 > "$scratch/vsa.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 12 1090,4162,5571,6053 56 gated 25 > "$scratch/gated.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 12 13331,16450 56 sol 16 > "$scratch/solwide.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 12 13331,16450 56 gated 25 > "$scratch/gatewide.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 8 65,129,577,4162,5571 56 sol 100 > "$scratch/full.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 48 16450 56 sol 16 > "$scratch/wide16450.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 48 13331 56 sol 16 > "$scratch/wide13331.csv"
for binary in "$before" "$after"
do
    for source in "$before" "$after"
    do
        extra=()
        if [[ "$binary" = "$after" && "$source" = "$after" ]]
        then
            extra=(split)
        fi
        "$scratch/$binary" "$scratch/ops.metal" "$scratch/$source.metal" "$scratch/$binary-$source.dat" "${extra[@]}"
        cmp "$scratch/$before-$before.dat" "$scratch/$binary-$source.dat"
    done
done
shasum -a 256 "$scratch"/*.dat
printf '%s\n' "$scratch"
```

The [combined CSV](routed-pairs.csv) adds the source file stem as the `suite` column. Each shape has two sets of routes. The random set samples tiles at the chosen rate. The local set visits neighbouring tiles around each query. The percentage is a generator input. The visits column gives the actual count. The full suite requests 100 percent, with the local window clipped at the ends. The two wide repeats use 48 rounds per route pattern.

Each candidate pair compares original and changed kernels. Each control pair uses the original twice. Compare the median of `original_ms / comparison_ms` within a suite, row count and variant. Both execution orders occur equally often. The GPU timestamps cover one dispatch per command buffer. The probe compares every output byte and the extra 256 bytes at the end of each buffer. It also checks that the original outputs are finite.

The dispatch probe exercises partial windows, offsets, gate values and grid validation. On this machine all four combinations of runtime and kernel libraries produced 38,215,680 bytes with SHA-256 `7dec288c986d3e3c35baab731f120bd0509b5c9e07d42c2e5f6034a65cc66d9e`. Compare the four files locally because numerical results can depend on compiler and hardware.

The [full-model checks](routed-generations.csv) use two seeds per workload. The CSV gives the exact arguments, executables, step times and hashes for all three hosts. Choose an empty output directory for each command. Compare decoded YUV and floating-point stereo PCM before encoding to AAC. The new builds used tree `dfe23d87e9d9cefc267442749115c38fcce20ef0`. The parent later changed one value generator in a Rust unit test. The published kernel also enforces padded queries at compile time and compares the query start and tile length as unsigned integers. Both lie in the range 0–64. We reran the probe with both runtimes and checked 104 candidate pairs and 104 controls with the final shader. CPU and GPU activity varied across the twelve runs, so use them for output parity.

For the pi-H3 run, check the step log for the percentage of tiles routed by Sol. Below 12,288 tokens Sol normally stays dense. FastH3 uses VSA from the first step. Each MP4 is an H.264/AAC preview. Use the linked FFV1 and PCM files to check parity.
