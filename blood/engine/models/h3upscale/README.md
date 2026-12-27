# H3 latent upscaling

`h3upscale.upscale(mut g, latent, frames, height, width)?` appends the learned 2× network to an h3graph graph. Register the upscaler's unprefixed SafeTensors headers in `g.tensors`. Use an FP32 buffer from the same graph with 24 rows and T×H×W columns, contiguous in W. The result has 24 rows and T×2H×2W columns. Both source spatial axes must be at least two. Discard the graph after a planning error.

The executor must include `layout.metal` and the existing `../h3reference/prepare.metal` after `ops.metal` in its operations library, plus the standard `matmul.metal` library with tensor operations. The reference packer takes all taps here. Use 256 threads per group for convolution and norm partials. Schedule the returned buffer as an output to release intermediates and checkpoint bindings at last use.

The graph computes the fixed scale embedding and folds modulation into the second affine using FP32 products. Reduction order can differ from Rust's CPU embedding. Convolutions use packed FP16 weights and activations, with FP32 biases, temporal weights and group statistics. Working memory scales with the enlarged clip, including the residual and current layer buffers. There is no expanded convolution patch matrix or per-frame approximation to clip statistics.

Headers must describe F32, F16 or BF16 tensors with contiguous block numbering from zero. The shared 32-group reduction has four channel slots per thread and 256 threads. Hidden widths must be multiples of 32 up to 1024 and widths below 256 must divide 256. Kernel element counts must fit u32. Device memory and tensor operation support are executor constraints.

`h3upscale.resize_video(data, channels, frames, h, w, height, width)?` returns a planar FP32 vector for arbitrary positive target dimensions without a checkpoint or GPU. It samples pixel centres independently in each channel and frame, with clamped edges and constant auxiliary storage.

Tests use synthetic headers and Rust's bilinear example. They exercise graph construction and scheduling without compiling Metal, reading weights or measuring device accuracy.
