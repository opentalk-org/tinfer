use std::time::{Duration, Instant};

use serde::Serialize;
use tinfer::{Engine, Error, Result};

#[derive(Serialize)]
pub struct Sample {
    pub line: usize,
    pub step: usize,
    pub prompt: usize,
    pub seed: u64,
    pub start_ms: f64,
    pub end_ms: f64,
    pub ttfa_ms: Option<f64>,
    pub stall_ms: f64,
    pub speech_ms: f64,
    pub delivered_ms: f64,
    pub error: Option<String>,
}

#[derive(Clone, Copy, Debug)]
pub struct Window {
    pub start: Instant,
    pub end: Option<Instant>,
}

impl Window {
    // Keep requests that complete during the ramp on the negative side of the time axis.
    fn offset(self, at: Instant) -> f64 {
        ms(at.saturating_duration_since(self.start)) - ms(self.start.saturating_duration_since(at))
    }
}

pub struct Request<'a> {
    pub line: usize,
    pub step: usize,
    pub prompt: usize,
    pub text: &'a str,
    pub voice: &'a str,
    pub seed: u64,
}

pub fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn read(engine: &Engine, request: &Request, start: Instant, window: Window, sample: &mut Sample) -> Result<()> {
    let mut params = engine.stream_params();
    params.model = serde_json::json!({"seed": request.seed});
    let stream = engine.start_stream("codeclm", request.voice, request.text, params)?;
    let mut dry = None;
    while let Some(chunk) = stream.recv()? {
        let now = Instant::now();
        if chunk.audio.is_empty() {
            continue;
        }
        let audio = Duration::from_secs_f64(chunk.audio.len() as f64 / f64::from(chunk.sample_rate));
        if let Some(deadline) = dry {
            sample.stall_ms += ms(now.saturating_duration_since(deadline));
        }
        dry = Some(dry.map_or(now, |deadline| now.max(deadline)) + audio);
        if !chunk.source.is_empty() {
            sample.ttfa_ms.get_or_insert_with(|| ms(now - start));
            sample.speech_ms += ms(audio);
            // Count PCM on arrival. A stream spanning either boundary contributes only its in-window chunks.
            if now >= window.start && window.end.is_none_or(|end| now < end) {
                sample.delivered_ms += ms(audio);
            }
        }
        if !chunk.audio.iter().all(|v| v.is_finite()) {
            return Err(Error::Inference("non-finite samples".into()));
        }
    }
    stream.close()?;
    if sample.ttfa_ms.is_none() {
        return Err(Error::Inference("missing speech".into()));
    }
    Ok(())
}

pub fn synthesize(engine: &Engine, request: Request, window: Window, start: Instant) -> Sample {
    let mut sample = Sample {
        line: request.line,
        step: request.step,
        prompt: request.prompt,
        seed: request.seed,
        start_ms: window.offset(start),
        end_ms: 0.0,
        ttfa_ms: None,
        stall_ms: 0.0,
        speech_ms: 0.0,
        delivered_ms: 0.0,
        error: None,
    };
    if let Err(error) = read(engine, &request, start, window, &mut sample) {
        sample.error = Some(error.to_string());
        sample.delivered_ms = 0.0;
    }
    sample.end_ms = window.offset(Instant::now());
    sample
}
