// Build next to a copy of crates/mmh3-core/src/worker.rs.
// rustc -O --edition=2024 peer-full.rs
#![allow(dead_code)]
mod worker;
use std::io::{BufReader, BufWriter, Read};
use std::net::{TcpListener, TcpStream};
use std::time::Instant;
use worker::{Kind, ShardWrite};

const LIMIT: u64 = 4 << 30;
fn emit(out: &mut impl std::io::Write, len: usize, marks: usize) {
    let mut src = vec![87; len];
    let w = ShardWrite {
        to: 1,
        kind: 6,
        peer: 0,
        offset: 0,
        bytes: len as u64,
        last: 1,
    }
    .encode();
    for n in 0..marks {
        src[0] = n as u8;
        src[len - 1] = 17u8.wrapping_add(n as u8);
        worker::send(out, Kind::ShardWrite, 0, &w, &src).unwrap()
    }
}
fn read_step(input: &mut impl Read, dst: &mut [u8], direct: bool) {
    if direct {
        let w = ShardWrite::read(input, LIMIT).unwrap();
        assert_eq!(w.to, 1);
        let end = w
            .offset
            .checked_add(w.bytes)
            .filter(|&n| n <= dst.len() as u64)
            .unwrap();
        input
            .read_exact(&mut dst[w.offset as usize..end as usize])
            .unwrap();
    } else {
        let (h, b) = worker::receive(input, LIMIT).unwrap();
        assert_eq!(h.kind, Kind::ShardWrite);
        let (w, i) = ShardWrite::decode(&b).unwrap();
        assert_eq!(w.to, 1);
        let end = w
            .offset
            .checked_add(w.bytes)
            .filter(|&n| n <= dst.len() as u64)
            .unwrap();
        dst[w.offset as usize..end as usize].copy_from_slice(&b[i..]);
    }
}
fn trial(input: &mut impl Read, path: &str, dst: &mut [u8], steps: usize, r: usize) {
    let direct = r % 4 == 0 || r % 4 == 3;
    let start = Instant::now();
    for i in 0..steps {
        read_step(input, dst, direct);
        assert_eq!(dst[0], i as u8);
        assert_eq!(dst[dst.len() - 1], 17u8.wrapping_add(i as u8));
        std::hint::black_box(&dst);
    }
    let elapsed = start.elapsed().as_secs_f64();
    assert!(dst[1..dst.len() - 1].iter().all(|b| *b == 87));
    if r >= 4 {
        println!(
            "{path},{},{},{},{steps},{:.6}",
            dst.len(),
            r - 4,
            if direct { "direct" } else { "buffered" },
            elapsed * 1000.0
        );
    }
}
fn main() {
    let counts = [(2786 * 5376, 16), (2786 * 28 * 128 * 2, 16)];
    println!("source,payload_bytes,trial,mode,frames,total_ms");
    for (len, steps) in counts {
        let mut dst = vec![0; len];
        let mut file = Vec::new();
        emit(&mut file, len, steps);
        for r in 0..20 {
            trial(&mut file.as_slice(), "memory", &mut dst, steps, r);
        }
        drop(file);
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let addr = listener.local_addr().unwrap();
        let (tx, rx) = std::sync::mpsc::sync_channel::<()>(0);
        let writer = std::thread::spawn(move || {
            let mut out = BufWriter::with_capacity(4 << 20, TcpStream::connect(addr).unwrap());
            let mut src = vec![87; len];
            let w = ShardWrite {
                to: 1,
                kind: 6,
                peer: 0,
                offset: 0,
                bytes: len as u64,
                last: 1,
            }
            .encode();
            for _ in 0..20 {
                rx.recv().unwrap();
                for i in 0..steps {
                    src[0] = i as u8;
                    src[len - 1] = 17u8.wrapping_add(i as u8);
                    worker::send(&mut out, Kind::ShardWrite, 0, &w, &src).unwrap();
                }
            }
        });
        let mut rd = BufReader::with_capacity(4 << 20, listener.accept().unwrap().0);
        for r in 0..20 {
            tx.send(()).unwrap();
            trial(&mut rd, "tcp", &mut dst, steps, r);
        }
        writer.join().unwrap();
    }
}
