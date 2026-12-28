use mmh3::worker::Worker;
use mmh3_core::tokenizer::Tokenizer;
use std::{env, error::Error, fs::File, io::Write, time::Instant};
fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let mut worker = Worker::connect(&args[1], "")?;
    let ids = Tokenizer::h3().encode(&args[2]);
    let start = Instant::now();
    let text = worker.encode_text("text_encoder.h3.int8_convrot", &ids)?;
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(text.shape, [ids.len(), 5120]);
    assert_eq!(text.data.len(), ids.len() * 5120);
    let bytes: Vec<u8> = text.data.iter().flat_map(|x| x.to_le_bytes()).collect();
    File::create_new(&args[3])?.write_all(&bytes)?;
    println!("{} {seconds:.8}", ids.len());
    Ok(())
}