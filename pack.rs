use std::hint::black_box;
use std::time::Instant;
mod tensor {
    pub struct Tensor {
        pub shape: Vec<usize>,
        pub data: Vec<f32>,
    }
    impl Tensor {
        pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Self {
            Self { shape, data }
        }
    }
}
#[allow(dead_code)]
#[path = "candidate.rs"]
mod candidate;
#[allow(dead_code)]
#[path = "old.rs"]
mod old;
fn main() {
    let mut rng = 1u32;
    for (name, shape) in [
        ("dwd", vec![24, 22, 24, 40]),
        ("image", vec![24, 1, 128, 128]),
        ("wide", vec![24, 37, 48, 84]),
        ("tail", vec![24, 7, 12, 42]),
    ] {
        let size = shape.iter().product();
        let input = tensor::Tensor::new(
            shape,
            (0..size)
                .map(|_| {
                    rng = rng.wrapping_mul(747796405).wrapping_add(2891336453);
                    f32::from_bits(rng)
                })
                .collect(),
        );
        let a = old::patchify_video(&input);
        let b = candidate::patchify_video(&input);
        assert!(
            a.iter()
                .map(|x| x.to_bits())
                .eq(b.iter().map(|x| x.to_bits()))
        );
        let n = (12_000_000 / size).max(5);
        let mut ratios = vec![];
        for i in 0..10 {
            let mut result = [0.0; 2];
            for &arm in if i % 2 == 0 { &[0, 1] } else { &[1, 0] } {
                let func = if arm == 0 {
                    old::patchify_video
                } else {
                    candidate::patchify_video
                };
                let timer = Instant::now();
                for _ in 0..n {
                    black_box(func(black_box(&input)));
                }
                result[arm] = timer.elapsed().as_secs_f64() * 1e6 / n as f64;
            }
            ratios.push(result[0] / result[1]);
            println!(
                "{} {} {:.2} {:.2} {:.3}",
                name, i, result[0], result[1], ratios[i]
            );
        }
        ratios.sort_by(f64::total_cmp);
        println!("{} median {:.3}", name, 0.5 * (ratios[4] + ratios[5]));
    }
}
