//! Write fixed-seed PCM and chunk metadata for a byte-for-byte comparison across two builds.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Duration;

use tinfer::markup::{Action, Control, Event, Input, Language, Prosody, Setting, Source, Style};
use tinfer::{AlignmentType, Config, Engine, Stream, StreamEvent};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

struct Case {
    name: &'static str,
    model: &'static str,
    voice: &'static str,
    alignment: AlignmentType,
    settings: serde_json::Value,
    inputs: Vec<Input>,
}

fn text(value: &str) -> Input {
    Input::Text(value.into())
}

fn cases() -> Vec<Case> {
    let style = Style { source: Source::Name("whispering".into()), strength: Some(0.8) };
    let prosody = Prosody { rate: Some(Setting::Relative(1.05)), pitch: Some(Setting::Relative(1.0)), volume: None, duration: None };
    vec![
        Case {
            name: "carry",
            model: "codeclm",
            voice: "magda",
            alignment: AlignmentType::Word,
            settings: serde_json::json!({"seed": 42}),
            inputs: vec![text("Dzień dobry, w czym mogę pomóc? Proszę powiedzieć, jaki termin pani odpowiada.")],
        },
        Case {
            name: "greedy",
            model: "codeclm",
            voice: "best",
            alignment: AlignmentType::Char,
            settings: serde_json::json!({"seed": 700, "temperature": 0.0, "carry": false}),
            inputs: vec![text("Czy jest już późno? Sprawdzę godzinę.")],
        },
        Case {
            name: "guided",
            model: "codeclm",
            voice: "magda",
            alignment: AlignmentType::Word,
            settings: serde_json::json!({"seed": 200, "top_k": 7}),
            inputs: vec![Input::Open(Control::Style(style)), text("Proszę mówić nieco ciszej."), Input::Close],
        },
        Case {
            name: "timeline",
            model: "codeclm",
            voice: "magda",
            alignment: AlignmentType::Word,
            settings: serde_json::json!({"seed": 96, "top_k": 1026}),
            inputs: vec![
                text("To było zabawne"),
                Input::Event(Event::Action(Action::Name("laughter".into()))),
                text("naprawdę."),
                Input::Event(Event::Mark("pause".into())),
                Input::Event(Event::Break { time: Some(Duration::from_millis(120)) }),
                Input::Open(Control::Voice(Source::Name("best".into()))),
                text("Zgadzam się."),
                Input::Close,
            ],
        },
        Case {
            name: "adapter64",
            model: "codeclm/r1",
            voice: "magda",
            alignment: AlignmentType::None,
            settings: serde_json::json!({"seed": 201, "top_k": 1}),
            inputs: vec![text("Przesyłam potwierdzenie wizyty na podany adres.")],
        },
        Case {
            name: "english",
            model: "codeclm/s1",
            voice: "best",
            alignment: AlignmentType::Char,
            settings: serde_json::json!({"seed": 542, "top_k": 80}),
            inputs: vec![
                Input::Open(Control::Language(Language::Tag("en".into()))),
                text("Your appointment is on Thursday morning."),
                Input::Close,
            ],
        },
        Case {
            name: "adapter128",
            model: "codeclm/d1",
            voice: "magda",
            alignment: AlignmentType::Word,
            settings: serde_json::json!({"seed": 12, "temperature": 0.65}),
            inputs: vec![Input::Open(Control::Prosody(prosody)), text("Wszystko jest już gotowe."), Input::Close],
        },
    ]
}

fn record(stream: Stream, path: &Path, mut first: Option<StreamEvent>) -> Result<()> {
    let mut pcm = BufWriter::new(File::create(path.with_extension("f32le"))?);
    let mut metadata = BufWriter::new(File::create(path.with_extension("txt"))?);
    let mut samples = 0;
    loop {
        let mut event = match first.take() {
            Some(event) => event,
            None => stream.recv_event()?,
        };
        if let StreamEvent::Audio(chunk) = &mut event {
            assert_eq!(chunk.sample_rate, 24_000);
            write!(metadata, "{} ", chunk.audio.len())?;
            samples += chunk.audio.len();
            for value in chunk.audio.drain(..) {
                assert!(value.is_finite());
                pcm.write_all(&value.to_le_bytes())?;
            }
        }
        writeln!(metadata, "{event:?}")?;
        if matches!(event, StreamEvent::End { finished: true }) {
            break;
        }
    }
    assert!(samples > 0);
    pcm.flush()?;
    metadata.flush()?;
    stream.close()?;
    println!("{} {samples} samples", path.display());
    Ok(())
}

fn incremental(engine: &Engine, root: &Path) -> Result<()> {
    let mut params = engine.stream_params();
    params.model = serde_json::json!({"seed": 71});
    params.timeout = Duration::from_secs(30);
    let stream = engine.create_stream("codeclm", "magda", params)?;
    // Whitespace makes the last word available to the incremental tokenizer.
    stream.add_text("W takim razie chciałabym poprosić o sprawdzenie terminu mojej wizyty ")?;
    let first = stream.recv_event()?;
    assert!(matches!(&first, StreamEvent::Audio(chunk) if !chunk.audio.is_empty()));
    stream.add_text("i wysłanie potwierdzenia.")?;
    stream.flush(4)?;
    stream.complete(vec![text(" Dziękuję za rozmowę.")])?;
    record(stream, &root.join("stream"), Some(first))
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [config, directory] = args.as_slice() else {
        return Err("usage: codeclm_parity CONFIG OUTPUT_DIRECTORY".into());
    };
    let root = Path::new(directory);
    fs::create_dir_all(root)?;
    let config: Config = serde_yaml::from_str(&fs::read_to_string(config)?)?;
    let engine = Engine::new(config)?;
    for case in cases() {
        let mut params = engine.stream_params();
        params.alignment_type = case.alignment;
        params.model = case.settings;
        let stream = engine.create_stream(case.model, case.voice, params)?;
        stream.complete(case.inputs)?;
        record(stream, &root.join(case.name), None)?;
    }
    incremental(&engine, root)?;
    let cancelled = engine.start_stream("codeclm", "magda", "Proszę chwilę poczekać.", engine.stream_params())?;
    assert!(cancelled.recv()?.is_some());
    cancelled.cancel()?;
    cancelled.close()?;
    engine.stop()?;
    Ok(())
}
