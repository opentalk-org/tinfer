use crate::phonemizer_pool::Phonemizer;
use thiserror::Error;

mod align;
mod char_match;
mod espeak;
mod phonemizer_pool;
mod split;
mod tokenize;
mod utf8;

pub use align::AlignmentSpan;

#[derive(Debug, Error)]
pub enum AlignrustError {
    #[error("{0}")]
    Message(String),
}

#[derive(Clone)]
pub struct EngineConfig {
    pub language: String,
    pub tie: bool,
}

/// Alignment for one language over a pool of forked espeak workers. The pool serializes
/// access per worker, so one engine serves concurrent callers.
pub struct Engine {
    phonemizer: phonemizer_pool::ForkedEspeakPool,
}

impl Engine {
    pub fn new(language: &str, tie: bool, espeak_workers: usize) -> Result<Self, AlignrustError> {
        let cfg = EngineConfig { language: language.to_owned(), tie };
        Ok(Self { phonemizer: phonemizer_pool::ForkedEspeakPool::new(&cfg, espeak_workers.max(1))? })
    }

    pub fn text_to_phonemes(&self, text: &str) -> Result<String, AlignrustError> {
        self.phonemizer.text_to_phonemes(text)
    }

    pub fn align(&self, text: &str, punctuation: &str, threads: usize) -> (Vec<String>, Vec<String>) {
        align::align_text_with_threads(&self.phonemizer, text, punctuation, |a, b| split::split_by_punctuation_impl(a, b), threads.max(1))
    }

    pub fn align_with_spans(&self, text: &str, punctuation: &str, threads: usize) -> Vec<align::AlignmentSpan> {
        let (tokens, phonemes) = self.align(text, punctuation, threads);
        align::add_spans(text, &tokens, &phonemes)
    }

    pub fn align_batch(&self, texts: &[String], punctuation: &str, threads: usize) -> Vec<(Vec<String>, Vec<String>)> {
        align::align_texts_batch_with_threads(&self.phonemizer, texts, punctuation, |a, b| split::split_by_punctuation_impl(a, b), threads.max(1))
    }

    pub fn align_batch_with_spans(&self, texts: &[String], punctuation: &str, threads: usize) -> Vec<Vec<AlignmentSpan>> {
        let aligned = self.align_batch(texts, punctuation, threads);
        texts.iter().zip(aligned).map(|(text, (tokens, phonemes))| align::add_spans(text, &tokens, &phonemes)).collect()
    }
}

pub fn split_by_punctuation(text: &str, punctuation: &str) -> Result<(Vec<String>, Vec<(i32, String)>), AlignrustError> {
    Ok(split::split_by_punctuation_impl(text, punctuation))
}

#[cfg(test)]
mod tests {
    use super::Engine;

    #[test]
    fn batch_spans_match_individual_alignment() {
        let texts = vec!["Ala ma kota.".to_owned(), "Kot ma Alę!".to_owned()];
        let engine = Engine::new("pl", true, 2).unwrap();
        let expected = texts.iter().map(|text| engine.align_with_spans(text, ";:,.!?", 2)).collect::<Vec<_>>();
        let actual = engine.align_batch_with_spans(&texts, ";:,.!?", 2);

        for (expected_text, actual_text) in expected.iter().zip(actual) {
            assert_eq!(expected_text.len(), actual_text.len());
            for (expected_span, actual_span) in expected_text.iter().zip(actual_text) {
                assert_eq!(expected_span.token, actual_span.token);
                assert_eq!(expected_span.phonemes, actual_span.phonemes);
                assert_eq!((expected_span.start, expected_span.end), (actual_span.start, actual_span.end));
            }
        }
    }
}
