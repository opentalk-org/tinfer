//! A stream's committed text on its way to the model: tokenized chunks become units within the
//! model's limit, and text the model has no tokens for is passed over as rendered silence.

use std::time::Instant;

use super::engine::Delivery;
use super::request::Request;
use super::segment::{PreparedUnit, segment};
use crate::models::Token;
use crate::{Error, Result};

impl Request {
    /// Takes the tokens of every committed chunk, in order, and queues the chunks as units; a
    /// unit that starts the model waits for others to batch with until `batch_at`. A duration
    /// is fitted to one unit, so its span fails when it needs more.
    pub fn accept(&mut self, tokens: Vec<Vec<Token>>, max_tokens: usize, batch_at: Instant) -> Result<()> {
        self.batch_at = Some(batch_at);
        let chunks = std::mem::take(&mut self.chunks);
        assert_eq!(chunks.len(), tokens.len(), "one token list per committed chunk");
        for (chunk, tokens) in chunks.into_iter().zip(tokens) {
            if self.scope.controls.duration.is_some() && tokens.len() > max_tokens {
                return Err(Error::Validation(format!(
                    "ssml.prosody.duration: the enclosed text takes {} tokens, more than the {max_tokens} one unit holds",
                    tokens.len()
                )));
            }
            match tokens.is_empty() {
                true => self.prepared.push_back(PreparedUnit { text: chunk.text, source: chunk.source, tokens }),
                false => self.prepared.extend(segment(chunk, tokens, max_tokens)),
            }
        }
        self.pass_silent();
        Ok(())
    }

    /// Text without tokens renders nothing, so it is never handed to the model: once it is next
    /// in line it counts as delivered, and the stream moves on to its events or its end.
    pub fn pass_silent(&mut self) {
        let mut passed = false;
        while let Some(unit) = self.prepared.pop_front_if(|unit| unit.tokens.is_empty()) {
            self.committed = unit.source.end;
            passed = true;
        }
        if passed && !self.emit_events() && self.idle() {
            let _ = self.output.send(Delivery::End(self.finished));
        }
    }
}
