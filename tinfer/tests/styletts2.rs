#![cfg(feature = "cuda")]

use std::path::Path;
use std::time::Duration;

use tinfer::markup::{Control, Input, Prosody, Setting};
use tinfer::{Device, Engine, ModelConfig, StreamParams};

mod common;

fn styletts2(device: Device, max_batch: usize) -> ModelConfig {
    ModelConfig {
        id: "styletts2".into(),
        model: "styletts2".into(),
        path: Path::new("missing-export").into(),
        device,
        max_batch,
        max_streams: 64,
        settings: serde_json::json!({}),
    }
}

#[test]
fn styletts2_rejects_cpu_before_reading_artifacts() {
    let error = Engine::new(common::config(vec![styletts2(Device::Cpu, 4)])).err().expect("CPU StyleTTS2 must fail during loading");

    assert_eq!(error.to_string(), "StyleTTS2 runs only on CUDA devices");
}

#[test]
fn styletts2_rejects_batches_beyond_the_runtime_limit() {
    let error = Engine::new(common::config(vec![styletts2(Device::Auto, 17)])).err().expect("batch 17 must fail during loading");

    assert_eq!(error.to_string(), "StyleTTS2 max_batch must be at most 16");
}

const SHORT: &str = "Hello there.";
const LONG: &str = "The quick brown fox jumps over the lazy dog, and then it runs far away across the wide green \
                    fields, past the old mill and the quiet river, until the evening light fades behind the hills.";
const TWO: &str = "This is the first sentence. And this one follows it without a seam.";

/// Every sample of a rendered text: real, bounded, and audible.
fn check_audio(label: &str, audio: &[f32]) {
    let rms = (audio.iter().map(|sample| sample * sample).sum::<f32>() / audio.len() as f32).sqrt();
    let peak = audio.iter().fold(0.0_f32, |peak, sample| peak.max(sample.abs()));
    eprintln!("{label}: {} samples ({:.2} s), RMS {rms:.4}, peak {peak:.3}", audio.len(), audio.len() as f32 / 24_000.0);
    assert!(audio.iter().all(|sample| sample.is_finite()), "{label} has non-finite samples");
    assert!(audio.len().is_multiple_of(600), "{label} is not whole 25 ms frames");
    assert!(rms > 1e-2 && peak < 1.5, "{label} is silent or clipping: RMS {rms}, peak {peak}");
}

/// The exported model with its first voice.
fn exported() -> (ModelConfig, String) {
    let path = std::env::var("TINFER_STYLETTS2_EXPORT").expect("TINFER_STYLETTS2_EXPORT names a StyleTTS2 export");
    let voice = std::fs::read_dir(Path::new(&path).join("voices"))
        .unwrap()
        .map(|entry| entry.unwrap().path().file_stem().unwrap().to_string_lossy().into_owned())
        .next()
        .expect("the export has a voice");
    let mut model = styletts2(Device::Auto, 16);
    model.path = path.into();
    model.settings = serde_json::json!({
        "use_diffusion": true, "diffusion_steps": 5, "embedding_scale": 1.0, "style_interpolation_factor": 0.7,
        "alpha": 0.3, "beta": 0.7, "speed": 1.0, "phonemized": false, "seed": 7, "apply_text_normalization": "auto"
    });
    (model, voice)
}

/// Renders texts through the engine, several streams at once so the model batches units of
/// different lengths, one of them several windows long and one of two sentences.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_STYLETTS2_EXPORT naming an export with a voice"]
fn styletts2_renders_streams_through_the_engine() {
    let (model, voice) = exported();
    let engine = Engine::new(common::config(vec![model])).unwrap();
    let render = |text: &str| engine.generate_full("styletts2", &voice, text, engine.stream_params()).unwrap().audio;
    let texts = [SHORT, LONG, TWO, SHORT, LONG, TWO];
    let rendered = std::thread::scope(|scope| {
        let handles = texts.map(|text| scope.spawn(move || render(text)));
        handles.map(|handle| handle.join().unwrap())
    });
    for (text, audio) in texts.iter().zip(&rendered) {
        check_audio(&text[..12], audio);
    }
    assert!(rendered[1].len() > 2 * 128 * 600, "the long text spans several windows");
    if let Ok(directory) = std::env::var("TINFER_STYLETTS2_OUTPUT") {
        for (index, audio) in rendered.iter().enumerate() {
            let bytes = audio.iter().flat_map(|sample| sample.to_le_bytes()).collect::<Vec<_>>();
            std::fs::write(Path::new(&directory).join(format!("{index}.f32")), bytes).unwrap();
        }
    }
    engine.stop().unwrap();
}

/// One chunk of thousands of phonemes, far past the encoder's 511, renders whole: the engine
/// cuts it into units the model takes, and their audio covers the text in order.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_STYLETTS2_EXPORT naming an export with a voice"]
fn styletts2_renders_a_chunk_longer_than_the_encoder_takes() {
    let (model, voice) = exported();
    let engine = Engine::new(common::config(vec![model])).unwrap();
    let text = format!("{} 4815162342 3141592653589793 2718281828459045", [LONG; 6].join(" "));
    let params = tinfer::StreamParams { chunk_length_schedule: vec![100_000], ..engine.stream_params() };
    let stream = engine.create_stream("styletts2", &voice, params).unwrap();
    stream.add_text(&text).unwrap();
    stream.force_generate().unwrap();
    let chunks = stream.collect_audio().unwrap();
    stream.close().unwrap();
    engine.stop().unwrap();
    let audio = chunks.iter().flat_map(|chunk| chunk.audio.iter().copied()).collect::<Vec<_>>();
    check_audio("long chunk", &audio);
    assert!(audio.len() > 40 * 24_000, "over 40 seconds of speech");
    let covered = chunks.iter().filter(|chunk| !chunk.source.is_empty()).map(|chunk| chunk.source.clone()).collect::<Vec<_>>();
    assert_eq!((covered[0].start, covered.last().unwrap().end), (0, text.len()));
    assert!(covered.windows(2).all(|pair| pair[0].end <= pair[1].start || pair[0] == pair[1]), "audio follows the text in order");
}

/// Markup the model renders: a rate gives the very audio of the speed setting it equals, a
/// duration fits the unit to whole frames of its length, and a pitch shift keeps the timing.
#[test]
#[ignore = "needs a CUDA GPU and TINFER_STYLETTS2_EXPORT naming an export with a voice"]
fn styletts2_renders_markup_controls() {
    let (model, voice) = exported();
    let engine = Engine::new(common::config(vec![model])).unwrap();
    let render = |inputs: Vec<Input>, settings: serde_json::Value| {
        let stream = engine.create_stream("styletts2", &voice, StreamParams { model: settings, ..engine.stream_params() }).unwrap();
        stream.push(inputs).unwrap();
        stream.finish().unwrap();
        let audio = stream.collect_audio().unwrap().into_iter().flat_map(|chunk| chunk.audio).collect::<Vec<_>>();
        stream.close().unwrap();
        audio
    };
    let prosody = |rate, pitch, duration| Input::Open(Control::Prosody(Prosody { rate, pitch, volume: None, duration, tolerance: None }));
    let text = |text: &str| Input::Text(text.into());
    let none = serde_json::json!({});

    let fast = render(vec![text(TWO)], serde_json::json!({ "speed": 1.3 }));
    let rated = render(vec![prosody(Some(Setting::Relative(1.3)), None, None), text(TWO), Input::Close], none.clone());
    assert!(fast == rated, "a 130% rate renders as speed 1.3");
    let fitted = render(vec![prosody(None, None, Some(Duration::from_secs(2))), text(SHORT), Input::Close], none.clone());
    check_audio("2 s duration", &fitted);
    assert_eq!(fitted.len(), 2 * 24_000, "the duration is met in whole frames");
    let base = render(vec![text(SHORT)], none.clone());
    let higher = render(vec![prosody(None, Some(Setting::Relative(3.0)), None), text(SHORT), Input::Close], none);
    check_audio("pitch +3st", &higher);
    assert!(base.len() == higher.len() && base != higher, "a pitch shift changes the sound, not the timing");
    engine.stop().unwrap();
}
