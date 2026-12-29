# Reproduce the INT8 projection measurements

Use an Apple M5 Max, Xcode with Metal 4 and a clone containing the two revisions below. Save [the kernel probe](product-pairs.swift) and [the dispatch probe](product-runtime.swift) to a directory, set `probes` to its absolute path and run these Bash commands in the clone. The probes use deterministic inputs and safe Metal maths. They require no checkpoint.

```bash
set -eo pipefail
: "${probes:?Set probes to the directory with the Swift files}"
scratch=$(mktemp -d)
before=6f7d7eea0ad891de94856542472f920c0f7dd6c4
after=95c77461f0c07f5182d9b60faf271de8495cf349
for rev in "$before" "$after"
do
    git show "$rev:crates/mmh3-metal/kernels/matmul.metal" > "$scratch/$rev.metal"
    git show "$rev:crates/mmh3-metal/native/runtime.swift" > "$scratch/$rev.swift"
    xcrun swiftc -O -parse-as-library "$scratch/$rev.swift" "$probes/product-runtime.swift" -o "$scratch/$rev"
done
git show "$after:crates/mmh3-metal/kernels/ops.metal" > "$scratch/ops.metal"
xcrun swiftc -O "$probes/product-pairs.swift" -o "$scratch/pairs"
for rank in 0 17 128
do
    "$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" "$rank" > "$scratch/rank$rank.csv"
done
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

The [combined CSV](product-pairs.csv) concatenates the three rank files and keeps one header. Compare the original GPU time with the second GPU time in each pair. Use the median of `original_gpu_ms / comparison_gpu_ms` after selecting a shape and a variant. Control pairs run the original kernel twice. Both execution orders occur equally often. Five independent weight buffers rotate through the rounds. Rank 0 omits the adapter, rank 17 exercises an incomplete block and rank 128 also enables bias.

The depth-256 cases stress partial rows and columns. For the model shapes, filter out depth 256 and select `out`, `fc1` or `fc2`. Each has 12 candidate pairs and 12 control pairs per row count and rank. The first feed-forward projection splits the gate and value halves. Each pair compares every output byte and checks 256 extra bytes in each destination.

The runtime probe runs the C interface used by Rust and Blood. It includes invalid launches, direct and cached pipeline keys and all four combinations of the original and changed Swift and Metal files. On this machine the four 26,681,840-byte results had SHA-256 `d00022424fd5ad02f3c39448f9ba44f822407d4e49ddb18ae1d47871b0908284`. Compare files locally because results may depend on the hardware and compiler.

The [generation checks](product-runs.csv) use source tree `01f96446db2770459654bdf0edfc268222122510`. Only the Rust test data changed after those builds. The CSV gives the options, prompts, seeds, executable hashes, timings and decoded hashes for each host. These are parity checks with one run per host and workload. Only the kernel probe provides repeated timing comparisons.
