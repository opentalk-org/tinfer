use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::Deserialize;

use super::base::{Model, Progress, Recording, SessionSpec, StepInput, StepOutput, TextInput, Token, TokenizeInput, Unit};
use crate::text::boundary_before;
use crate::{Alignment, AlignmentItem, AlignmentType, Error, ModelConfig, ModelInfo, Result};

#[derive(Deserialize)]
struct Id {
    id: String,
}

#[derive(Deserialize)]
struct Manifest {
    sample_rate: u32,
    language: String,
    languages: Vec<Id>,
    voices: Vec<Id>,
    /// Characters per unit, so tests can make the engine cut text.
    max_tokens: usize,
}

/// Per-stream settings; unknown keys are accepted because frontends forward their own fields.
#[derive(Deserialize)]
struct Settings {
    /// Characters rendered per step; all remaining characters when absent.
    characters_per_call: Option<usize>,
}

struct Pending {
    unit: Unit,
    rendered: usize,
}

struct Session {
    alignment: AlignmentType,
    characters_per_call: Option<usize>,
    pending: VecDeque<Pending>,
    /// The last step said no more text follows; an incremental stub renders its last unit only then.
    ended: bool,
}

struct Stub {
    info: ModelInfo,
    voices: Vec<String>,
    sample_rate: u32,
    text_input: TextInput,
    max_tokens: usize,
    /// Its folder: while a file named `unhealthy` is in it the stub reports that it cannot
    /// render, so tests can take a model out of service and bring it back.
    folder: PathBuf,
    sessions: Mutex<HashMap<u64, Session>>,
}

pub fn load(config: &ModelConfig, text_input: TextInput) -> Result<Arc<dyn Model>> {
    let source = fs::read_to_string(config.path.join("manifest.toml")).map_err(|error| Error::Validation(error.to_string()))?;
    let manifest: Manifest = toml::from_str(&source).map_err(|error| Error::Validation(format!("invalid stub manifest: {error}")))?;
    if manifest.sample_rate == 0
        || manifest.max_tokens == 0
        || !manifest.languages.iter().any(|language| language.id == manifest.language)
        || manifest.voices.is_empty()
    {
        return Err(Error::Validation("invalid stub manifest".into()));
    }
    let model_id = config.id.clone();
    Ok(Arc::new(Stub {
        info: ModelInfo {
            model_id: model_id.clone(),
            supported_languages: manifest.languages.into_iter().map(|language| language.id).collect(),
            default_language: manifest.language,
            sample_rate: manifest.sample_rate,
            features: Vec::new(),
            styles: Vec::new(),
            actions: Vec::new(),
        },
        voices: manifest.voices.into_iter().map(|voice| voice.id).collect(),
        sample_rate: manifest.sample_rate,
        text_input,
        max_tokens: manifest.max_tokens,
        folder: config.path.clone(),
        sessions: Mutex::new(HashMap::new()),
    }))
}

impl Model for Stub {
    fn info(&self) -> &ModelInfo {
        &self.info
    }

    fn voices(&self) -> Vec<String> {
        self.voices.clone()
    }

    fn add_voice(&self, _name: &str, _recording: &Recording) -> Result<()> {
        Err(Error::Validation("the stub model's voices are fixed".into()))
    }

    fn remove_voice(&self, _name: &str) -> Result<()> {
        Err(Error::Validation("the stub model's voices are fixed".into()))
    }

    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn health(&self) -> Result<()> {
        match self.folder.join("unhealthy").exists() {
            true => Err(Error::Inference("the stub model is marked unhealthy".into())),
            false => Ok(()),
        }
    }

    fn text_input(&self) -> TextInput {
        self.text_input
    }

    fn fixed_settings(&self) -> &'static [&'static str] {
        &[]
    }

    fn open(&self, stream: u64, spec: &SessionSpec) -> Result<()> {
        let settings: Settings = serde_json::from_value(serde_json::Value::Object(spec.settings.clone()))
            .map_err(|error| Error::Validation(format!("invalid stub settings: {error}")))?;
        let session = Session {
            alignment: spec.alignment,
            characters_per_call: settings.characters_per_call,
            pending: VecDeque::new(),
            ended: false,
        };
        self.sessions.lock().expect("stub session lock poisoned").insert(stream, session);
        Ok(())
    }

    /// One token per character.
    fn tokenize(&self, inputs: &[TokenizeInput]) -> Vec<Result<Vec<Token>>> {
        inputs
            .iter()
            .map(|input| {
                Ok(input
                    .text
                    .char_indices()
                    .map(|(at, character)| Token {
                        id: u32::from(character),
                        source: at..at + character.len_utf8(),
                        boundary: boundary_before(input.text, at),
                    })
                    .collect())
            })
            .collect()
    }

    fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    fn capacity(&self) -> usize {
        usize::MAX
    }

    fn step(&self, batch: &[StepInput]) -> Result<Vec<Result<StepOutput>>> {
        let mut sessions = self.sessions.lock().expect("stub session lock poisoned");
        let mut audio = Vec::with_capacity(batch.len());
        let mut ranges = Vec::with_capacity(batch.len());
        for input in batch {
            let session = sessions.get_mut(&input.stream).ok_or_else(|| Error::Inference("stub stream is not open".into()))?;
            session.ended = input.end_of_input || (session.ended && input.units.is_empty());
            session.pending.extend(input.units.iter().cloned().map(|unit| Pending { unit, rendered: 0 }));
            let reads_ahead = self.text_input == TextInput::Incremental && session.pending.len() == 1 && !session.ended;
            let limit = if reads_ahead { 0 } else { session.characters_per_call.unwrap_or(usize::MAX) };
            let front = session.pending.front().ok_or_else(|| Error::Inference("stub step has no unfinished unit".into()))?;
            let characters = front.unit.text.chars().skip(front.rendered).take(limit).collect::<Vec<_>>();
            let end = front.rendered + characters.len();
            audio.push(render(&characters));
            ranges.push((front.rendered, end, reads_ahead));
        }
        Ok(batch
            .iter()
            .zip(ranges)
            .zip(audio)
            .map(|((input, (start, end, reads_ahead)), audio)| {
                let session = sessions.get_mut(&input.stream).expect("stream was found above");
                let front = session.pending.front_mut().expect("stream has an unfinished unit");
                front.rendered = end;
                let progress = match (reads_ahead, end == front.unit.text.chars().count()) {
                    (true, _) => Progress::NeedsInput,
                    (false, true) => Progress::Finished,
                    (false, false) => Progress::Rendering,
                };
                // Each later voice is quieter, so tests can tell which voice rendered a unit.
                let voice = self.voices.iter().position(|voice| *voice == front.unit.scope.voice).expect("engine validates voices");
                let gain = 1.0 / (voice + 1) as f32;
                let output = StepOutput {
                    audio: audio.iter().map(|sample| sample * gain).collect(),
                    alignment: (!reads_ahead).then(|| alignment(session.alignment, &front.unit.text, start, end)).flatten(),
                    unit: front.unit.id,
                    progress,
                };
                if progress == Progress::Finished {
                    session.pending.pop_front();
                }
                Ok(output)
            })
            .collect())
    }

    fn close(&self, stream: u64) -> Result<()> {
        self.sessions.lock().expect("stub session lock poisoned").remove(&stream);
        Ok(())
    }
}

/// A deterministic tone per character, a few samples long, so tests can check what was rendered.
fn render(characters: &[char]) -> Vec<f32> {
    characters
        .iter()
        .enumerate()
        .flat_map(|(index, character)| std::iter::repeat_n((u32::from(*character) % 200) as f32 / 200.0, 40 + index % 3))
        .collect()
}

fn alignment(kind: AlignmentType, text: &str, start: usize, end: usize) -> Option<Alignment> {
    (kind != AlignmentType::None).then(|| Alignment {
        kind,
        items: text
            .char_indices()
            .enumerate()
            .filter(|(index, _)| *index >= start && *index < end)
            .map(|(_, (offset, character))| AlignmentItem {
                item: character.to_string(),
                span: offset..offset + character.len_utf8(),
                start_ms: 0,
                end_ms: 1,
                open: false,
            })
            .collect(),
        whole: false,
    })
}
