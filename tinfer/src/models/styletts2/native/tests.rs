//! Compares each stage of a decoder window with fp32 PyTorch activations; see `testing`.

use super::source::Source;
use super::testing::{Reference, check, setup, store_frames, upload};
use super::{Decoder, FEATURES, Network, SAMPLES_PER_FRAME, WINDOW_CORE, WINDOW_FRAMES, WindowInput};
use crate::gpu::{DType, Gpu, RowPool};

/// One reference tensor per item, concatenated along the batch.
fn stacked(prefixes: &[&str], tensor: impl Fn(&str) -> Vec<f32>) -> Vec<f32> {
    prefixes.iter().flat_map(|prefix| tensor(prefix)).collect()
}

/// Compares a downloaded batch item by item, each against its own reference.
fn check_items(name: &str, prefixes: &[&str], actual: &[f32], expected: impl Fn(&str) -> Vec<f32>, tolerance: f32) {
    let size = actual.len() / prefixes.len();
    for (item, prefix) in prefixes.iter().enumerate() {
        check(&format!("{prefix} {name}"), &actual[item * size..(item + 1) * size], &expected(prefix), tolerance);
    }
}

const BATCHES: [[&str; 2]; 2] = [["bc0.w0", "bc1.w0"], ["bc0.w1", "bc1.w1"]];

/// Each window's core: the frame it starts at and the frames it renders.
fn cores(reference: &Reference, prefixes: &[&str]) -> Vec<i32> {
    stacked(prefixes, |prefix| reference.get(&format!("{prefix}.in.core")).0).into_iter().map(|value| value as i32).collect()
}

#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS / TINFER_NATIVE_REFERENCE"]
fn decoder_window_matches_reference() {
    let (reference, network, mut gpu) = setup();
    gpu.reserve_for(|gpu| stages(gpu, &network, &reference, &BATCHES[0], false)).unwrap();
    for prefixes in BATCHES {
        stages(&mut gpu, &network, &reference, &prefixes, true).unwrap();
    }
}

/// Runs each stage on the reference's inputs to it, not on this runtime's previous stage: the
/// source's sine phase is `cumsum(F0) · 300`, so F0 differences far below fp16 resolution
/// would still decorrelate the harmonics, and every stage after them.
fn stages(gpu: &mut Gpu, network: &Network, reference: &Reference, prefixes: &[&str], compare: bool) -> crate::Result<()> {
    let batch = prefixes.len();
    let input = |name: &'static str| move |prefix: &str| reference.get(&format!("{prefix}.in.{name}")).0;
    let output = |name: &'static str| move |prefix: &str| reference.get(&format!("{prefix}.{name}")).0;
    let channels = |name: &'static str| move |prefix: &str| reference.channels_last(&format!("{prefix}.{name}"));
    let curves = 2 * WINDOW_FRAMES;
    let frames = Source::frames(curves);
    let mark = gpu.mark();
    let encoding = upload(gpu, batch, WINDOW_FRAMES, 640, &stacked(prefixes, channels("in.en")), DType::F16);
    let asr = upload(gpu, batch, WINDOW_FRAMES, 512, &stacked(prefixes, channels("in.asr")), DType::F32);
    let style = upload(gpu, batch, 1, 128, &stacked(prefixes, input("s")), DType::F16);
    let speaker = upload(gpu, batch, 1, 128, &stacked(prefixes, input("ref")), DType::F16);
    let start = upload(gpu, batch, 1, 9, &stacked(prefixes, input("phase")), DType::F32);
    let cores = gpu.alloc(DType::I32, batch, 1, 2, 0);
    gpu.upload(&cores, &self::cores(reference, prefixes))?;
    let seeds = gpu.alloc(DType::U64, batch, 1, 1, 0);
    gpu.upload(&seeds, &prefixes.iter().map(|prefix| reference.seed(prefix)).collect::<Vec<_>>())?;
    let reference_f0 = upload(gpu, batch, curves, 1, &stacked(prefixes, output("f0")), DType::F32);
    let reference_energy = upload(gpu, batch, curves, 1, &stacked(prefixes, output("n")), DType::F32);
    let reference_backbone = upload(gpu, batch, curves, 512, &stacked(prefixes, channels("backbone")), DType::F32);

    let f0 = gpu.alloc(DType::F32, batch, curves, 1, 0);
    let energy = gpu.alloc(DType::F32, batch, curves, 1, 0);
    network.prosody.run(gpu, &encoding, &style, &f0, &energy)?;
    let next = gpu.alloc(DType::F32, batch, 1, 9, 0);
    let harmonic = gpu.alloc(DType::F16, batch, frames, 22, network.generator.harmonic_halo());
    network.source.harmonic(gpu, &reference_f0, &start, &cores, &seeds, &next, &harmonic)?;
    let decoded = gpu.alloc(DType::F32, batch, curves, 512, 0);
    network.backbone.run(gpu, &asr, &reference_f0, &reference_energy, &speaker, &decoded)?;
    let spectrum = gpu.alloc(DType::F32, batch, frames, 22, 0);
    network.generator.run(gpu, &reference_backbone, &harmonic, &speaker, &spectrum)?;
    let audio = gpu.alloc(DType::F32, batch, 1, WINDOW_CORE * SAMPLES_PER_FRAME, 0);
    network.source.inverse(gpu, &spectrum, &cores, &audio)?;
    if compare {
        check_items("f0", prefixes, &gpu.download::<f32>(&f0)?, output("f0"), 2e-3);
        check_items("energy", prefixes, &gpu.download::<f32>(&energy)?, output("n"), 2e-3);
        check_items("next phase", prefixes, &gpu.download::<f32>(&next)?, output("next_phase"), 1e-4);
        let padded = harmonic.padded_rows() * 22;
        let halo = harmonic.halo * 22;
        let values = gpu.download::<half::f16>(&harmonic)?;
        let values =
            values.chunks(padded).flat_map(|item| item[halo..padded - halo].iter().map(|value| value.to_f32())).collect::<Vec<_>>();
        let magnitudes = |values: &[f32]| values.chunks(22).flat_map(|row| row[..11].to_vec()).collect::<Vec<_>>();
        check_items("harmonic magnitude", prefixes, &magnitudes(&values), |prefix| magnitudes(&channels("harmonic")(prefix)), 5e-3);
        check_items("backbone", prefixes, &gpu.download::<f32>(&decoded)?, channels("backbone"), 5e-3);
        // The source's phases at near-zero magnitudes are ill-conditioned, and the Nyquist phase
        // jumps between 0 and π wherever its real part crosses zero, so this runtime's source
        // flips a fraction of a percent of them against the reference's. The difference that
        // leaves is about the same in every window, so it is bounded absolutely: relative to a
        // window of tail noise only it would look large.
        let audio = gpu.download::<f32>(&audio)?;
        for (item, prefix) in prefixes.iter().enumerate() {
            let actual = &audio[item * audio.len() / batch..(item + 1) * audio.len() / batch];
            let expected = output("audio")(prefix);
            let difference = (actual.iter().zip(&expected).map(|(a, e)| (a - e) * (a - e)).sum::<f32>() / actual.len() as f32).sqrt();
            eprintln!("{prefix} audio: difference RMS {difference:.2e}");
            assert!(difference < 2e-3, "{prefix} audio differs from the reference by RMS {difference:.2e}");
        }
    }
    gpu.release(mark);
    Ok(())
}

/// Root mean square per 600-sample frame.
fn frame_levels(audio: &[f32]) -> Vec<f32> {
    audio
        .chunks(SAMPLES_PER_FRAME)
        .map(|frame| (frame.iter().map(|value| value * value).sum::<f32>() / frame.len() as f32).sqrt())
        .collect()
}

/// Both windows of both items through `Decoder`, carrying the phase between windows; replaying
/// the first again must reproduce it exactly. Chained, F0's small differences decorrelate the sines, so this
/// checks the wiring by frame levels and phases rather than samples.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_NATIVE_WEIGHTS / TINFER_NATIVE_REFERENCE"]
fn chained_windows_follow_reference() {
    let (reference, network, gpu) = setup();
    let reference = &reference;
    let store = RowPool::new(gpu.context, FEATURES, 4 * WINDOW_FRAMES).unwrap();
    let mut decoder = Decoder::new(&network, gpu.context, store.table(), 2).unwrap();
    let channels = |name: &'static str| move |prefix: &str| reference.channels_last(&format!("{prefix}.{name}"));
    let input = |name: &'static str| move |prefix: &str| reference.get(&format!("{prefix}.in.{name}")).0;
    let inputs = |prefixes: &[&str]| {
        (
            stacked(prefixes, channels("in.en")),
            stacked(prefixes, channels("in.asr")),
            stacked(prefixes, input("s")),
            stacked(prefixes, input("ref")),
        )
    };
    let seeds = |prefixes: &[&str]| prefixes.iter().map(|prefix| reference.seed(prefix)).collect::<Vec<_>>();
    let initial = stacked(&BATCHES[0], input("phase"));
    let mut phase = initial.clone();
    let mut first = None;
    for prefixes in &BATCHES {
        let (encoding, asr, style, speaker) = inputs(prefixes);
        let (_rows, rows) = store_frames(&store, &encoding, &asr);
        let seeds = seeds(prefixes);
        let cores = cores(reference, prefixes);
        let window = WindowInput { batch: 2, rows: &rows, style: &style, reference: &speaker, cores: &cores, pitch: &[1.0, 1.0], phase: &phase, seeds: &seeds };
        let output = decoder.run(&window).unwrap();
        check_items("chained next phase", prefixes, &output.phase, |prefix| reference.get(&format!("{prefix}.next_phase")).0, 5e-2);
        let levels = frame_levels(&output.audio);
        check_items("chained frame levels", prefixes, &levels, |prefix| frame_levels(&reference.get(&format!("{prefix}.audio")).0), 1e-1);
        phase = output.phase.clone();
        first.get_or_insert(output);
    }
    let (encoding, asr, style, speaker) = inputs(&BATCHES[0]);
    let (_rows, rows) = store_frames(&store, &encoding, &asr);
    let seeds = seeds(&BATCHES[0]);
    let cores = cores(reference, &BATCHES[0]);
    let window = WindowInput { batch: 2, rows: &rows, style: &style, reference: &speaker, cores: &cores, pitch: &[1.0, 1.0], phase: &initial, seeds: &seeds };
    let replayed = decoder.run(&window).unwrap();
    let first = first.expect("a first window");
    assert!(replayed.audio == first.audio && replayed.phase == first.phase, "the replayed graph differs from its eager run");
}
