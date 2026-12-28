use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;
fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap();
    let file = std::fs::File::open(&path).unwrap();
    let path = Path::new(&path);
    println!("trial,bytes,revision,reads,nanoseconds");
    for (case, (size, repeat)) in [
        (4096, 256),
        (102400, 96),
        (5242880, 16),
        (41943040, 5),
        (131072000, 3),
    ]
    .into_iter()
    .enumerate()
    {
        macro_rules! reader {
            ($krate:ident) => {{
                use $krate::{
                    safetensors::SafeTensors,
                    streaming::{Arrangement, Files, Unit, UnitReader},
                };
                let model = SafeTensors::open(path).unwrap();
                let item = model
                    .tensors()
                    .iter()
                    .find(|x| x.byte_count() == size)
                    .unwrap();
                let mut files = Files::default();
                let piece = files.piece(&model, item);
                let mut unit = Unit::new("measured");
                let mut expected = vec![0u8; size];
                file.read_exact_at(&mut expected, piece.offset).unwrap();
                unit.insert(
                    &item.name,
                    item.dtype,
                    item.shape.clone(),
                    vec![piece],
                    Arrangement::Contiguous,
                );
                let mut reader = UnitReader::new(&files).unwrap();
                let mut target = vec![0u8; unit.bytes()];
                move |trial: usize, repeat: u64| {
                    let start = Instant::now();
                    for _ in 0..repeat {
                        reader
                            .read(&unit, std::hint::black_box(&mut target))
                            .unwrap();
                    }
                    let time = start.elapsed().as_nanos();
                    assert!(target[..size] == expected);
                    if trial > 0 {
                        println!("{trial},{size},{},{repeat},{time}", stringify!($krate));
                    }
                }
            }};
        }
        let mut old = reader!(previous);
        let mut new = reader!(candidate);
        old(0, 1);
        new(0, 1);
        for trial in 1..=10 {
            if (case + trial) % 2 == 0 {
                old(trial, repeat);
                new(trial, repeat);
            } else {
                new(trial, repeat);
                old(trial, repeat);
            }
        }
    }
}
