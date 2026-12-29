# Reproduce the unmasked FP16 attention measurements

Use an Apple M5 Max, Xcode with Metal 4 and a clone containing the two revisions below. Save [the kernel probe](attention-pairs.swift) and [the dispatch probe](attention-runtime.swift) in one directory. In the mmh3 clone, set `probes` to that directory and run the commands below in Bash. The measurements use 128 values per head, FP16 operands, FP32 accumulation, consecutive fragments and the safe Metal maths mode. No checkpoint is needed.

```bash
set -eo pipefail
: "${probes:?Set probes to the directory with the Swift files}"
scratch=$(mktemp -d)
before=9b7480d3fc40c97095ed4382d3a862295f33dbd3
after=6f7d7eea0ad891de94856542472f920c0f7dd6c4
for rev in "$before" "$after"
do
    git show "$rev:crates/mmh3-metal/kernels/matmul.metal" > "$scratch/$rev.metal"
    git show "$rev:crates/mmh3-metal/native/runtime.swift" > "$scratch/$rev.swift"
    xcrun swiftc -O -parse-as-library "$scratch/$rev.swift" "$probes/attention-runtime.swift" -o "$scratch/$rev"
done
git show "$after:crates/mmh3-metal/kernels/ops.metal" > "$scratch/ops.metal"
xcrun swiftc -O "$probes/attention-pairs.swift" -o "$scratch/pairs"
unset HEADS KV NWIN EXTRA SCALE
HEADS=4 KV=2 NWIN=3 EXTRA=0 "$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 4 1,15,16,17,31,32,33,47,48,49,63,64,65,79,96,97,127,128,129,192,193,255,256,257 > "$scratch/tail.csv"
HEADS=4 KV=1 NWIN=2 EXTRA=31 SCALE=2 "$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 4 1,15,16,17,31,32,33,47,48,49,63,64,65,95,96,97,127,128,129,159,160,161,192 > "$scratch/suffix.csv"
HEADS=6 KV=3 NWIN=4 EXTRA=-31 "$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 4 32,33,47,48,49,64,65,79,95,96,97,112,127,128,129,159,160,161,191,192,193 > "$scratch/prefix.csv"
"$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" 16 65,128,565,1090,4162,5571,6053 > "$scratch/measure.csv"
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

The [combined CSV](attention-pairs.csv) adds the source file stem as the `suite` column. In `measure`, each row count has 16 candidate pairs and 16 control pairs, each split evenly between the two execution orders. The controls compare the original kernel with itself. For each candidate pair, divide `initial_ms` by `changed_ms` and report the median of those ratios. The times cover the GPU command only. Each launch writes into one of two differently initialised buffers with an additional 256 bytes checked for overwritten data.

The dispatch probe uses the C interface used by both hosts. It exercises a cached pipeline over repeated calls, then checks the split and original launch conventions against the same tensors. On the tested M5 Max each of the four files contained 15,595,520 bytes and had SHA-256 `c8dbdb1ec0c690b0072ff205b9c8fd92a8459082e414f97275192207717486b5`. Compare files locally because other compiler and hardware combinations may round differently.

For the [full model checks](attention-runs.csv) use the listed arguments and checkpoints on the same machine, and compare decoded RGB or video frames and floating-point PCM before encoding to AAC. These runs check the output of each host and workload once. Only the kernel probe is a repeated timing comparison.
