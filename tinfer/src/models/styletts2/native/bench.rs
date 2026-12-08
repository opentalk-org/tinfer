//! Load time, device memory and latency of the native runtime at its serving limits (batch 16,
//! 512 tokens). Measurements, not checks: `cargo test --release --features cuda bench -- --ignored --nocapture`.

use std::path::PathBuf;
use std::time::Instant;

use cudarc::driver::result;

use super::testing::store_frames;
use super::{Decoder, EncoderInput, FEATURES, EncoderRunner, Network, SAMPLES_PER_FRAME, StyleControls, WINDOW_CORE, WINDOW_FRAMES, WINDOW_PRE, WindowInput};
use crate::gpu::{Context, Gpu, RowPool};

const CAPACITY: usize = 16;
const MAX_TOKENS: usize = 512;
const SIGMAS: [f32; 5] = [3.0, 1.0, 0.1, 0.01, 1e-4];

fn used_mib() -> f64 {
    let (free, total) = result::mem_get_info().expect("query device memory");
    (total - free) as f64 / (1 << 20) as f64
}

/// Deterministic values in [-1, 1).
fn values(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..count)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
        })
        .collect()
}

struct EncoderData {
    tokens: Vec<i32>,
    lengths: Vec<i32>,
    /// Every item writes the same pool rows: only the timing matters.
    targets: Vec<i32>,
    floats: [Vec<f32>; 3],
    ones: Vec<f32>,
    halves: Vec<f32>,
    previous: Vec<f32>,
    flags: [Vec<i32>; 2],
}

impl EncoderData {
    fn new(batch: usize, rows: usize) -> Self {
        let tokens = values(batch * rows, 1).iter().map(|value| ((value + 1.0) * 88.0) as i32 + 1).collect();
        Self {
            tokens,
            lengths: vec![rows as i32; batch],
            targets: vec![0; batch],
            floats: [values(batch * 256, 2).iter().map(|value| value * 0.3).collect(), values(batch * 256, 3), values(batch * 4 * 256, 4)],
            ones: vec![1.0; batch],
            halves: vec![0.5; batch],
            previous: vec![0.0; batch * 256],
            flags: [vec![1; batch], vec![0; batch]],
        }
    }

    fn input(&self) -> EncoderInput<'_> {
        EncoderInput {
            batch: self.lengths.len(),
            tokens: &self.tokens,
            lengths: &self.lengths,
            targets: &self.targets,
            reference: &self.floats[0],
            noise: &self.floats[1],
            step_noise: &self.floats[2],
            sigmas: &SIGMAS,
            controls: StyleControls {
                scale: &self.ones,
                alpha: &self.halves,
                beta: &self.halves,
                use_diffusion: &self.flags[0],
                has_previous: &self.flags[1],
                previous: &self.previous,
                interpolation: &self.halves,
            },
        }
    }
}

fn time(runs: usize, mut run: impl FnMut()) -> f64 {
    run();
    let started = Instant::now();
    for _ in 0..runs {
        run();
    }
    started.elapsed().as_secs_f64() * 1e3 / runs as f64
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS"]
fn bench() {
    let weights = PathBuf::from(std::env::var("TINFER_NATIVE_WEIGHTS").expect("TINFER_NATIVE_WEIGHTS names weights.safetensors"));
    let started = Instant::now();
    let context = Context::primary(0).unwrap();
    let initialized = started.elapsed().as_secs_f64() * 1e3;
    let base = used_mib();
    let started = Instant::now();
    let network = Network::load(context, &weights).unwrap();
    let loaded = started.elapsed().as_secs_f64() * 1e3;
    let after_weights = used_mib();
    let store = RowPool::new(context, FEATURES, CAPACITY * WINDOW_FRAMES).unwrap();
    let largest = EncoderData::new(CAPACITY, MAX_TOKENS);
    let mut encoder = EncoderRunner::new(&network.encoder, context, store.table(), &largest.input()).unwrap();
    let mut decoder = Decoder::new(&network, context, store.table(), CAPACITY).unwrap();
    let ready = started.elapsed().as_secs_f64() * 1e3;
    let after_ready = used_mib();
    let (_frames, rows) = store_frames(&store, &values(CAPACITY * WINDOW_FRAMES * 640, 5), &values(CAPACITY * WINDOW_FRAMES * 512, 6));
    let window_data = |batch: usize| [values(batch * 128, 7), values(batch * 128, 8), vec![0.0; batch * 9]];
    let first = Instant::now();
    let [style, reference, phase] = window_data(1);
    let cores = [WINDOW_PRE as i32, WINDOW_CORE as i32];
    let window = WindowInput { batch: 1, rows: &rows[..WINDOW_FRAMES], style: &style, reference: &reference, cores: &cores, pitch: &[1.0], phase: &phase, seeds: &[7] };
    decoder.run(&window).unwrap();
    let first = first.elapsed().as_secs_f64() * 1e3;
    eprintln!(
        "load: CUDA context {initialized:.0} ms; then weights {loaded:.0} ms, ready with arenas and {CAPACITY} captured batch sizes {ready:.0} ms; first window {first:.1} ms"
    );
    eprintln!(
        "device memory (MiB): context {base:.0}, weights {:.0}, arenas and graphs {:.0} (encoder {:.0}, decoder {:.0}), total {after_ready:.0}",
        after_weights - base,
        after_ready - after_weights,
        encoder.reserved() as f64 / (1 << 20) as f64,
        decoder.reserved() as f64 / (1 << 20) as f64
    );
    for batch in [1, 4, 16] {
        for rows in [48, 128, 256] {
            let data = EncoderData::new(batch, rows);
            let input = data.input();
            let elapsed = time(10, || drop(encoder.run(&network.encoder, &input).unwrap()));
            eprintln!("encoder batch {batch:>2} tokens {rows:>3}: {elapsed:.2} ms");
        }
    }
    for batch in [1, 4, 16] {
        let [style, reference, phase] = window_data(batch);
        let seeds = vec![7u64; batch];
        let cores = cores.repeat(batch);
        let pitch = vec![1.0; batch];
        let rows = &rows[..batch * WINDOW_FRAMES];
        let window = WindowInput { batch, rows, style: &style, reference: &reference, cores: &cores, pitch: &pitch, phase: &phase, seeds: &seeds };
        let elapsed = time(20, || drop(decoder.run(&window).unwrap()));
        let audio = (batch * WINDOW_CORE * SAMPLES_PER_FRAME) as f64 / 24.0;
        eprintln!("decoder window batch {batch:>2}: {elapsed:.2} ms, real-time factor {:.4}", elapsed / audio);
    }
}

fn report(title: &str, totals: &[(String, f32, usize)]) {
    let total = totals.iter().map(|entry| entry.1).sum::<f32>();
    eprintln!("{title}: {total:.2} ms device time");
    for (label, milliseconds, count) in totals.iter().take(18) {
        eprintln!("  {milliseconds:>8.3} ms {:>5.1}% {count:>5}× {label}", 100.0 * milliseconds / total);
    }
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS"]
fn profile() {
    let weights = PathBuf::from(std::env::var("TINFER_NATIVE_WEIGHTS").expect("TINFER_NATIVE_WEIGHTS names weights.safetensors"));
    let context = Context::primary(0).unwrap();
    let network = Network::load(context, &weights).unwrap();
    for batch in [1, 4, 16] {
        let mut gpu = Gpu::new(context).unwrap();
        gpu.reserve_for(|gpu| {
            let buffers = super::window::Buffers::alloc(gpu, batch);
            network.compute(gpu, &buffers)
        })
        .unwrap();
        let buffers = super::window::Buffers::alloc(&mut gpu, batch);
        gpu.upload(&buffers.encoding, &values(batch * WINDOW_FRAMES * 640, 5)).unwrap();
        gpu.upload(&buffers.asr, &values(batch * WINDOW_FRAMES * 512, 6)).unwrap();
        gpu.upload(&buffers.style, &values(batch * 128, 7)).unwrap();
        gpu.upload(&buffers.reference, &values(batch * 128, 8)).unwrap();
        gpu.zero(&buffers.phase).unwrap();
        gpu.upload(&buffers.seeds, &vec![7u64; batch]).unwrap();
        network.compute(&mut gpu, &buffers).unwrap();
        gpu.start_profile();
        network.compute(&mut gpu, &buffers).unwrap();
        report(&format!("decoder window batch {batch}"), &gpu.finish_profile().unwrap());
    }
    let store = RowPool::new(context, FEATURES, MAX_TOKENS).unwrap();
    let data = EncoderData::new(16, 256);
    let mut encoder = EncoderRunner::new(&network.encoder, context, store.table(), &data.input()).unwrap();
    encoder.profile(&network.encoder, &data.input()).unwrap();
    report("encoder batch 16 tokens 256", &encoder.profile(&network.encoder, &data.input()).unwrap());
}
