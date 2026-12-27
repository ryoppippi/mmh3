kernel void h3_upscale_rows(device const float *x [[buffer(0)]],
                            device const float *stats [[buffer(1)]],
                            device half *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    const uint c = i % 32;
    y[i] = c < 24 ? half((x[c * p[1] + i / 32] - stats[c]) / stats[24 + c]) : half(0);
}

kernel void h3_upscale_latent(device const half *x [[buffer(0)]],
                              device const float *stats [[buffer(1)]],
                              device float *y [[buffer(2)]], constant uint *p [[buffer(3)]],
                              uint i [[thread_position_in_grid]]) {
    if (i >= p[0]) return;
    const uint c = i % 24;
    y[c * p[1] + i / 24] = float(x[i]) * stats[24 + c] + stats[c];
}
