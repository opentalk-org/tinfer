//! Compares the native passes with fp32 PyTorch values dumped by `tinfer-codeclm-reference`.
//! They need a CUDA GPU and the model, so they run only when asked for:
//! `TINFER_CODECLM_WEIGHTS=… TINFER_CODECLM_REFERENCE=… cargo test --features cuda -- --ignored`.

use std::path::PathBuf;

use safetensors::{Dtype, SafeTensors};

use super::{CODEBOOK_SIZE, CODEBOOKS, HIDDEN, Network, Pool, RowInput, forward};
use crate::gpu::{Context, Gpu};

/// Rows of a pass while the voice and the text are filled in.
const FILL_ROWS: usize = 128;

struct Reference {
    bytes: Vec<u8>,
}

impl Reference {
    fn load() -> Self {
        let path = PathBuf::from(std::env::var("TINFER_CODECLM_REFERENCE").expect("TINFER_CODECLM_REFERENCE names the reference dump"));
        Self { bytes: std::fs::read(path).expect("read reference dump") }
    }

    fn floats(&self, name: &str) -> Vec<f32> {
        let file = SafeTensors::deserialize(&self.bytes).expect("parse reference dump");
        let view = file.tensor(name).unwrap_or_else(|_| panic!("reference lacks {name}"));
        assert_eq!(view.dtype(), Dtype::F32, "{name} is fp32");
        view.data().chunks_exact(4).map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap())).collect()
    }

    fn integers(&self, name: &str) -> Vec<i32> {
        let file = SafeTensors::deserialize(&self.bytes).expect("parse reference dump");
        let view = file.tensor(name).unwrap_or_else(|_| panic!("reference lacks {name}"));
        assert_eq!(view.dtype(), Dtype::I64, "{name} is int64");
        view.data().chunks_exact(8).map(|bytes| i64::from_le_bytes(bytes.try_into().unwrap()) as i32).collect()
    }
}

fn setup() -> (Reference, Network, Gpu) {
    let context = Context::primary(0).unwrap();
    let weights = PathBuf::from(std::env::var("TINFER_CODECLM_WEIGHTS").expect("TINFER_CODECLM_WEIGHTS names weights.safetensors"));
    (Reference::load(), Network::load(context, &weights).unwrap(), Gpu::new(context).unwrap())
}

fn relative_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "compared lengths differ");
    let difference = actual.iter().zip(expected).map(|(a, e)| (a - e) * (a - e)).sum::<f32>();
    (difference / expected.iter().map(|e| e * e).sum::<f32>()).sqrt()
}

fn best(logits: &[f32]) -> usize {
    logits.iter().enumerate().max_by(|left, right| left.1.total_cmp(right.1)).expect("logits are not empty").0
}

fn code_row(codes: &[i32]) -> [i32; CODEBOOKS] {
    codes.try_into().expect("eight codes a row")
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_CODECLM_WEIGHTS / TINFER_CODECLM_REFERENCE"]
fn forced_rows_reproduce_the_reference_logits() {
    let (reference, network, mut gpu) = setup();
    const VOICE: i32 = 0;
    const STREAM: i32 = 1;
    let trash = 2;
    let filler = RowInput { token: 0, codes: [0; CODEBOOKS], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0 };
    let context = gpu.context;
    let mut pool = Pool::new(context, 32, 3).unwrap();
    gpu.reserve_for(|gpu| forward(gpu, &network, &pool, &[filler; FILL_ROWS], 0, true).map(drop)).unwrap();
    pool.clear(&mut gpu).unwrap();
    let pages = pool.take(16).unwrap();
    pool.list(&mut gpu, VOICE as usize, &pages[..8]).unwrap();
    pool.list(&mut gpu, STREAM as usize, &pages[8..]).unwrap();

    let prefix = reference.integers("prefix_tokens");
    let voice = reference.integers("voice_codes");
    let text = prefix.iter().map(|token| (*token, [0; CODEBOOKS]));
    let audio = voice.chunks(CODEBOOKS).map(|codes| (-1, code_row(codes)));
    let voice_rows = text
        .chain(audio)
        .enumerate()
        .map(|(position, (token, codes))| RowInput {
            token,
            codes,
            prefix_table: trash,
            prefix_length: 0,
            own_table: VOICE,
            position: position as i32,
        })
        .collect::<Vec<_>>();
    for rows in voice_rows.chunks(FILL_ROWS) {
        forward(&mut gpu, &network, &pool, rows, 0, false).unwrap();
    }
    let prefix_length = voice_rows.len() as i32;
    let own = |position: usize, token: i32, codes: [i32; CODEBOOKS]| RowInput {
        token,
        codes,
        prefix_table: VOICE,
        prefix_length,
        own_table: STREAM,
        position: position as i32,
    };
    let request = reference.integers("request_tokens");
    let mut rows = request.iter().enumerate().map(|(position, token)| own(position, *token, [0; CODEBOOKS])).collect::<Vec<_>>();
    // The last token's row predicts the first row of codes, so it is the one to read.
    rows.rotate_right(1);
    let mut outputs = forward(&mut gpu, &network, &pool, &rows, 1, true).unwrap();

    let forced = reference.integers("rows");
    let expected = reference.floats("logits");
    let middle = reference.floats("middle");
    let width = CODEBOOKS * CODEBOOK_SIZE;
    let (mut worst, mut agreeing) = (0.0f32, 0);
    for (step, codes) in forced.chunks(CODEBOOKS).enumerate() {
        let wanted = &expected[step * width..][..width];
        worst = worst.max(relative_error(&outputs.logits, wanted));
        worst = worst.max(relative_error(&outputs.middle[..HIDDEN], &middle[step * HIDDEN..][..HIDDEN]));
        // Only codebooks past their delay are sampled; the others hold the begin code.
        let live = (step + 1).min(CODEBOOKS);
        agreeing +=
            (0..live).filter(|book| best(&outputs.logits[book * CODEBOOK_SIZE..][..CODEBOOK_SIZE]) == codes[*book] as usize).count();
        outputs = forward(&mut gpu, &network, &pool, &[own(request.len() + step, -1, code_row(codes))], 1, true).unwrap();
    }
    let sampled = forced.chunks(CODEBOOKS).enumerate().map(|(step, _)| (step + 1).min(CODEBOOKS)).sum::<usize>();
    eprintln!("worst relative error {worst:.3e}; greedy codes agree on {agreeing} of {sampled}");
    assert!(worst < 5e-2, "logits differ from the reference by {worst:.3e}");
    // The 8-bit weights move near ties between codes; the reference ran on bf16 ones.
    assert!(agreeing * 100 >= sampled * 94, "greedy codes agree on only {agreeing} of {sampled}");
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_CODECLM_WEIGHTS / TINFER_CODECLM_REFERENCE"]
fn the_codec_decodes_the_reference_audio() {
    let (reference, network, mut gpu) = setup();
    let codes = reference.integers("codec.codes");
    let frames = codes.len() / CODEBOOKS;
    let both = [codes.clone(), codes].concat();
    gpu.reserve_for(|gpu| network.codec.decode(gpu, &both, 2, frames).map(drop)).unwrap();
    let audio = network.codec.decode(&mut gpu, &both, 2, frames).unwrap();
    let expected = reference.floats("codec.audio");
    for window in audio.chunks(expected.len()) {
        let error = relative_error(window, &expected);
        eprintln!("codec relative error {error:.3e}");
        assert!(error < 2e-2, "codec audio differs from the reference by {error:.3e}");
    }
}

/// Where a decode pass spends its time at several batch sizes; prints, asserts nothing.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_CODECLM_WEIGHTS / TINFER_CODECLM_REFERENCE"]
fn decode_pass_timing() {
    let (_, network, mut gpu) = setup();
    const STREAMS: usize = 128;
    let trash = STREAMS as i32 + 1;
    let filler = RowInput { token: 0, codes: [0; CODEBOOKS], prefix_table: trash, prefix_length: 0, own_table: trash, position: 0 };
    let context = gpu.context;
    let mut pool = Pool::new(context, 5 + 2 * STREAMS, STREAMS + 2).unwrap();
    gpu.reserve_for(|gpu| forward(gpu, &network, &pool, &[filler; FILL_ROWS], 0, true).map(drop)).unwrap();
    pool.clear(&mut gpu).unwrap();
    let voice = pool.take(4).unwrap();
    pool.list(&mut gpu, STREAMS, &voice).unwrap();
    for stream in 0..STREAMS {
        let pages = pool.take(2).unwrap();
        pool.list(&mut gpu, stream, &pages).unwrap();
    }
    // Every row reads a 250-row voice and 100 rows of its own, as a take does a few seconds in.
    let row = |stream: usize| RowInput { token: -1, codes: [5; CODEBOOKS], prefix_table: STREAMS as i32, prefix_length: 250, own_table: stream as i32, position: 100 };
    for batch in [1, 8, 32, 64, 80, 128] {
        let rows = (0..batch).map(row).collect::<Vec<_>>();
        forward(&mut gpu, &network, &pool, &rows, batch, false).unwrap();
        let start = std::time::Instant::now();
        for _ in 0..20 {
            forward(&mut gpu, &network, &pool, &rows, batch, false).unwrap();
        }
        println!("batch {batch}: {:.2} ms a pass", start.elapsed().as_secs_f32() * 50.0);
        gpu.start_profile();
        forward(&mut gpu, &network, &pool, &rows, batch, false).unwrap();
        let spans = gpu.finish_profile().unwrap();
        let total = spans.iter().map(|span| span.1).sum::<f32>();
        println!("  device {total:.2} ms: {}", spans.iter().map(|(label, ms, count)| format!("{label} {ms:.2}/{count}")).collect::<Vec<_>>().join(", "));
    }
}

/// What a codec call costs at the sizes the lanes decode; prints, asserts nothing.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_CODECLM_WEIGHTS / TINFER_CODECLM_REFERENCE"]
fn codec_call_timing() {
    let (_, network, mut gpu) = setup();
    for (windows, frames) in [(1, 16), (8, 16), (1, 64), (4, 64)] {
        let codes = vec![5; windows * frames * CODEBOOKS];
        gpu.reserve_for(|gpu| network.codec.decode(gpu, &codes, windows, frames).map(drop)).unwrap();
        network.codec.decode(&mut gpu, &codes, windows, frames).unwrap();
        let start = std::time::Instant::now();
        for _ in 0..20 {
            network.codec.decode(&mut gpu, &codes, windows, frames).unwrap();
        }
        println!("codec {windows} windows of {frames} frames: {:.2} ms a call", start.elapsed().as_secs_f32() * 50.0);
    }
}
