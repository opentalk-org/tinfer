use std::ops::Range;
use std::time::Duration;

use super::key::Key;
use crate::engine::Delivery;
use crate::{Alignment, AlignmentItem, AudioChunk};

/// One delivery of a cached request. Audio is kept as the 16-bit samples every output format
/// is made from at most, at half the memory of the model's own.
pub(crate) enum Kept {
    Chunk { audio: Vec<i16>, sample_rate: u32, chunk_index: u64, source: Range<usize>, start_us: u64, alignment: Option<Alignment> },
    Mark { name: String, at_us: u64 },
    Break { at_us: u64, duration: Duration },
}

/// The 16-bit sample an output format makes of a model's sample.
fn quantize(sample: f32) -> i16 {
    (sample.clamp(-1.0, 1.0) * 32_767.0) as i16
}

/// A sample that quantizes to `sample` again: the middle of the values that do, as the
/// value at their edge may fall to the next one when it is scaled back.
fn restore(sample: i16) -> f32 {
    (f32::from(sample) + 0.5 * f32::from(sample.signum())) / 32_767.0
}

impl Kept {
    pub fn delivery(&self) -> Delivery {
        match self {
            Self::Chunk { audio, sample_rate, chunk_index, source, start_us, alignment } => Delivery::Chunk(AudioChunk {
                audio: audio.iter().copied().map(restore).collect(),
                sample_rate: *sample_rate,
                chunk_index: *chunk_index,
                source: source.clone(),
                start_us: *start_us,
                alignment: alignment.clone(),
            }),
            Self::Mark { name, at_us } => Delivery::Mark { name: name.clone(), at_us: *at_us },
            Self::Break { at_us, duration } => Delivery::Break { at_us: *at_us, duration: *duration },
        }
    }

    /// Roughly the memory the delivery takes.
    pub fn bytes(&self) -> usize {
        let held = match self {
            Self::Chunk { audio, alignment, .. } => {
                let items = alignment.iter().flat_map(|alignment| &alignment.items);
                audio.len() * size_of::<i16>() + items.map(|item| size_of::<AlignmentItem>() + item.item.len()).sum::<usize>()
            }
            Self::Mark { name, .. } => name.len(),
            Self::Break { .. } => 0,
        };
        size_of::<Self>() + held
    }

    pub fn audio(&self) -> Duration {
        match self {
            Self::Chunk { audio, sample_rate, .. } => Duration::from_secs_f64(audio.len() as f64 / f64::from(*sample_rate)),
            Self::Mark { .. } | Self::Break { .. } => Duration::ZERO,
        }
    }
}

/// The deliveries of a stream whose request is to be cached, kept as they leave.
pub(crate) struct Capture {
    pub key: Key,
    pub events: Vec<Kept>,
    /// The stream ended with all of its audio delivered; what follows is not the request's.
    pub whole: bool,
    /// The cache's count of removals when the stream started: an entry is not made of what
    /// was rendered before a removal that may have been meant for it.
    pub epoch: u64,
}

impl Capture {
    pub fn new(key: Key, epoch: u64) -> Self {
        Self { key, events: Vec::new(), whole: false, epoch }
    }

    /// Keeps a delivery; false when the stream ended short of its audio, and is not cached.
    pub fn note(&mut self, delivery: &Delivery) -> bool {
        if self.whole {
            return true;
        }
        match delivery {
            Delivery::Chunk(chunk) => self.events.push(Kept::Chunk {
                audio: chunk.audio.iter().copied().map(quantize).collect(),
                sample_rate: chunk.sample_rate,
                chunk_index: chunk.chunk_index,
                source: chunk.source.clone(),
                start_us: chunk.start_us,
                alignment: chunk.alignment.clone(),
            }),
            Delivery::Mark { name, at_us } => self.events.push(Kept::Mark { name: name.clone(), at_us: *at_us }),
            Delivery::Break { at_us, duration } => self.events.push(Kept::Break { at_us: *at_us, duration: *duration }),
            Delivery::End(true) => self.whole = true,
            Delivery::End(false) | Delivery::Flushed(_) | Delivery::Error(_) => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::{Capture, quantize, restore};
    use crate::engine::Delivery;
    use crate::engine::cache::key::Key;
    use crate::engine::registry::EntryId;
    use crate::{AlignmentType, Error};

    fn capture() -> Capture {
        let key = Key {
            entry: EntryId(1),
            model: "model".into(),
            variant: None,
            voice: "voice".into(),
            language: "en".into(),
            alignment: AlignmentType::None,
            settings: Default::default(),
            inputs: Vec::new(),
        };
        Capture::new(key, 0)
    }

    #[test]
    fn a_stream_that_ends_short_of_its_audio_is_not_kept() {
        for delivery in [Delivery::Error(Error::Cancelled), Delivery::End(false), Delivery::Flushed(1)] {
            assert!(!capture().note(&delivery));
        }
    }

    #[test]
    fn what_follows_the_end_of_a_whole_stream_changes_nothing() {
        let mut capture = capture();
        assert!(capture.note(&Delivery::End(true)));
        assert!(capture.note(&Delivery::Error(Error::Cancelled)));
        assert!(capture.whole && capture.events.is_empty());
    }

    #[test]
    fn every_kept_sample_is_delivered_as_one_that_quantizes_to_it() {
        for sample in i16::MIN + 1..=i16::MAX {
            assert_eq!(quantize(restore(sample)), sample);
        }
    }
}
