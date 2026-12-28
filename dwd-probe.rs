// Add this test to the tests module in crates/mmh3-metal/src/vae/dwd.rs.
// Point MMH3_DWD_WEIGHTS at the pi-H3 two-step patch and DWD_RAW at a fresh output file.
// Set DWD_GRID to 37x24x42 or 22x12x21. Run cargo test -p mmh3-metal --lib pool_probe -- --ignored --nocapture.
#[test]
#[ignore]
fn pool_probe() {
    let d = Device::shared().unwrap();
    let (linear, attention) = (LinearPrecision::Int8, AttentionPrecision::Fp16);
    let weights =
        SafeTensors::open(Path::new(&std::env::var("MMH3_DWD_WEIGHTS").unwrap())).unwrap();
    let dims = std::env::var("DWD_GRID")
        .unwrap()
        .split('x')
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    let grid: [usize; 3] = dims.try_into().unwrap();
    let n = grid.iter().product::<usize>();
    let decoder = MetalDwdDecoder::load(&weights, linear, attention).unwrap();
    let data = (0..n * INPUT)
        .map(|i| (((i * 167453) ^ (i >> 3)) % 65536) as f32 * 0.0001 - 3.1)
        .collect::<Vec<_>>();
    let values = Array::from_f32(&d, n, INPUT, &data).unwrap();
    drop(data);
    let features = DwdFeatures { values, grid };
    d.synchronize().unwrap();
    let path = std::env::var("DWD_RAW").unwrap();
    let start = d.stats();
    let t = std::time::Instant::now();
    let frames = decoder.decode(&features).unwrap();
    d.synchronize().unwrap();
    let dt = t.elapsed().as_secs_f64();
    let end = d.stats();
    println!(
        "DEC {:.5} {} {} {} {}",
        dt,
        end.buffer_allocations - start.buffer_allocations,
        end.buffer_reuses - start.buffer_reuses,
        end.command_buffers - start.command_buffers,
        end.peak_allocated_bytes
    );
    let bytes = frames.pixels.buffer.to_bytes().unwrap();
    use std::io::Write;
    std::fs::File::create_new(path)
        .unwrap()
        .write_all(&bytes)
        .unwrap();
}
