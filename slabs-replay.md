# Reproduce the planar QKV measurements

Use an Apple M5 Max with Xcode and Metal 4. Run this from a clone containing both revisions.
Save the [pair probe](slabs-pairs.swift), [burst probe](slabs-burst.swift) and [runtime probe](slabs-runtime.swift)
together and set `probes` to that directory. Each run writes to a new temporary directory. Close other GPU workloads first.

```bash
set -eo pipefail
: "${probes:?Set probes to the directory with the Swift files}"
scratch=$(mktemp -d)
before=1b496500b92e4a982cb9e2b37bf216fc9d06ee74
after=85af9d15ab94839c32f7af5323b9de53b5d9ba31
for rev in "$before" "$after"
do
    git show "$rev:crates/mmh3-metal/kernels/matmul.metal" > "$scratch/$rev.metal"
    git show "$rev:crates/mmh3-metal/native/runtime.swift" > "$scratch/$rev.swift"
    xcrun swiftc -O -parse-as-library "$scratch/$rev.swift" "$probes/slabs-runtime.swift" -o "$scratch/$rev"
done
git show "$after:crates/mmh3-metal/kernels/ops.metal" > "$scratch/ops.metal"
xcrun swiftc -O "$probes/slabs-pairs.swift" -o "$scratch/pairs"
xcrun swiftc -O "$probes/slabs-burst.swift" -o "$scratch/burst"
for rank in 0 17 128
do
    "$scratch/pairs" "$scratch/$before.metal" "$scratch/$after.metal" "$rank" > "$scratch/rank$rank.csv"
    "$scratch/burst" "$scratch/$before.metal" "$scratch/$after.metal" "$rank" > "$scratch/burst$rank.csv"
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

## What the CSV files measure

Each kernel run uses a depth of 5,376 and 56 heads of width 128. The rotary part spans 48 pairs.
All three LoRA ranks (0, 17 and 128) use the same seeds in each implementation. These are synthetic
matrices. The GPU times exclude model loading, prompt processing, sampling, decoding and output.

* The [individual pairs](slabs-pairs.csv) vary the sequence length across 21 sizes. A is the previous
  kernel. B is the split kernel in candidate rows and the previous kernel again in control rows.
  The first letter in the order runs first. Each row compares the complete Q, K and V outputs and
  their 256-byte guards. There are 756 candidate pairs and 756 control pairs.
* The [bursts](slabs-burst.csv) cover six sizes. Four command buffers run in ABBA or BAAB order.
  Each letter submits five projections with consecutive weight buffers from a rotating starting
  position. The times are for the five projections together. The comparison takes the mean for
  each letter. The final projection in each block is checked for equal Q, K and V bytes and intact
  guards. There are 216 candidate bursts and 216 control bursts.
* For a particular size and variant, divide `original_gpu_ms` by `comparison_gpu_ms` on each row
  and report the median of the 36 ratios. Group by order to check the effect of running first.
  The CSV files concatenate the three ranks with a single header.
* The runtime probe tests both versions of the Swift runtime with both versions of the shader.
  Each pairing writes 67,791,360 bytes from 180 cases. All four files had SHA-256
  `4ad03477029b429a7221da5e79b329ad13f95f6f93716a46c2574a76b9577f3f`.

See [the generation checks](slabs-runs.csv) for full process times and decoded hashes from the same
source tree. The rows include concurrent CPU and GPU work, GPU clocks and changes in swap use.
Use the separate kernel measurements to attribute changes to this patch.
