//! A stream's text on its way to the loop. Text comes in pieces, and a passage, one chunk of
//! sentences, is said while it still arrives: the loop gets the words there are and says all
//! but the last few, as how a word sounds depends on the words after it. When that audio is
//! about to run out the loop gets the longer text and goes on.

use std::collections::VecDeque;
use std::ops::Range;
use std::time::{Duration, Instant};

use super::CodecLm;
use crate::models::{Cue, Mark, Progress, Styling, Unit};
use super::settings::Params;
use super::shared::{Request, Stage};
use crate::{AlignmentType, Error, Result};

/// Words a passage needs before the loop starts on it.
const START: usize = 3;
/// Words at the end of the text so far that stay unsaid while more may follow.
const HOLD: usize = 2;

/// What a stream's step does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Next {
    /// Reports a unit of a passage that ended as finished.
    Finish(u64),
    /// Hands the loop the passage, to say so many words of it, or all of it.
    Start(Option<usize>),
    /// Hands the loop the longer text of the passage it paused in.
    Extend(Option<usize>),
    /// Takes the audio that is ready.
    Collect,
    /// Lets the audio handed out play on before the passage goes on.
    Idle,
    /// Nothing to say until more text comes.
    Wait,
}

/// The passage with every unit that has come: what the loop gets next.
pub(super) struct Draft {
    /// The units' texts and marks as one unit, under the id of the first.
    whole: Unit,
    /// The same without the whitespace at its end, in the model's tokens.
    pub unit: Unit,
    /// Each word's span of the text and its last token, when the passage can follow them.
    pub words: Option<Vec<(Range<usize>, usize)>>,
    /// Waiting units in it.
    taken: usize,
    /// The unit after it starts another passage.
    closed: bool,
}

/// The passage the loop has.
struct Passage {
    whole: Unit,
    /// Its units after the first, to report finished once it ends.
    members: Vec<u64>,
    /// Words the loop was to say before pausing.
    until: Option<usize>,
    paused: bool,
}

#[derive(Default)]
pub(super) struct Flow {
    /// Units no passage the loop has holds yet.
    waiting: VecDeque<Unit>,
    passage: Option<Passage>,
    pub draft: Option<Draft>,
    finished: VecDeque<u64>,
    /// No more text comes until the client sends some.
    ended: bool,
    /// When the audio handed out ends, played as it came.
    silent_at: Option<Instant>,
    /// When the passage went on with a longer text, until its next audio comes.
    pub resumed_at: Option<Instant>,
}

impl Flow {
    pub fn receive(&mut self, units: &[Unit], end_of_input: bool) {
        self.ended = end_of_input || (self.ended && units.is_empty());
        if !units.is_empty() {
            self.waiting.extend(units.iter().cloned());
            self.draft = None;
        }
    }

    /// Whether the loop has a take of this stream.
    pub fn running(&self) -> bool {
        self.passage.is_some()
    }

    /// The unit the stream's audio is reported under now.
    pub fn unit(&self) -> u64 {
        self.passage.as_ref().map_or_else(|| self.waiting[0].id, |passage| passage.whole.id)
    }

    /// The passage's units as one, with how many waiting units are in it: the loop's
    /// passage, or else the first waiting unit, and every unit that continues it.
    fn merged(&self) -> Option<(Unit, usize)> {
        let (mut whole, mut taken) = match &self.passage {
            Some(passage) => (passage.whole.clone(), 0),
            None => (self.waiting.front()?.clone(), 1),
        };
        for unit in self.waiting.iter().skip(taken).take_while(|unit| unit.continues) {
            let offset = whole.text.len();
            whole.cues.extend(unit.cues.iter().map(|cue| Cue { at: cue.at + offset, ..cue.clone() }));
            whole.text.push_str(&unit.text);
            taken += 1;
        }
        Some((whole, taken))
    }

    /// `lead` is how long before its audio runs out a paused passage goes on with the words
    /// that came: waiting gathers words, so the text and its audio run again only a few times.
    pub fn next(&self, now: Instant, lead: Duration) -> Next {
        if let Some(unit) = self.finished.front() {
            return Next::Finish(*unit);
        }
        let draft = self.draft.as_ref().expect("a stream in a step has text to say");
        let complete = draft.closed || self.ended;
        // The words to say of a text that may still grow.
        let target = draft.words.as_ref().filter(|_| !complete).map(|words| words.len().saturating_sub(HOLD));
        match (&self.passage, target) {
            (None, _) if complete => Next::Start(None),
            (None, Some(target)) if target + HOLD >= START => Next::Start(Some(target)),
            (Some(passage), _) if !passage.paused => Next::Collect,
            (Some(_), _) if complete => Next::Extend(None),
            (Some(passage), Some(target)) if passage.until.is_some_and(|said| target > said) => {
                match self.silent_at.is_none_or(|silent_at| now + lead >= silent_at) {
                    true => Next::Extend(Some(target)),
                    false => Next::Idle,
                }
            }
            _ => Next::Wait,
        }
    }

    /// The loop was handed the draft, to say `until` words of it.
    pub fn begin(&mut self, until: Option<usize>) {
        let draft = self.draft.as_mut().expect("the loop is handed a draft");
        let taken = self.waiting.drain(..std::mem::take(&mut draft.taken)).map(|unit| unit.id).collect::<Vec<_>>();
        let whole = draft.whole.clone();
        match &mut self.passage {
            Some(passage) => {
                passage.members.extend(taken);
                (passage.whole, passage.until, passage.paused) = (whole, until, false);
            }
            None => self.passage = Some(Passage { whole, members: taken[1..].to_vec(), until, paused: false }),
        }
    }

    /// Notes a chunk of `samples` samples at `rate` that left the loop at `stage`.
    pub fn collected(&mut self, stage: Stage, samples: usize, rate: u32, now: Instant) -> Result<Progress> {
        if samples > 0 {
            let from = self.silent_at.filter(|silent_at| *silent_at > now).unwrap_or(now);
            self.silent_at = Some(from + Duration::from_secs_f64(samples as f64 / f64::from(rate)));
        }
        Ok(match stage {
            Stage::Gone => return Err(Error::Catalog("the stream's voice or variant was removed".into())),
            Stage::Running => Progress::Rendering,
            Stage::Paused => {
                self.passage.as_mut().expect("a passage pauses in the loop").paused = true;
                Progress::Rendering
            }
            Stage::Ended => {
                let passage = self.passage.take().expect("a passage ends in the loop");
                self.finished.extend(passage.members);
                self.draft = None;
                Progress::Finished
            }
        })
    }

    pub fn finish(&mut self) {
        self.finished.pop_front();
    }
}

impl CodecLm {
    /// The draft of `flow`'s passage, in the model's tokens. A passage is tokenized whole, as
    /// tokens of its pieces may differ from the tokens of their text.
    pub(super) fn draft(&self, flow: &Flow) -> Result<Option<Draft>> {
        let Some((whole, taken)) = flow.merged() else { return Ok(None) };
        let text = whole.text.trim_end();
        let cues = whole.cues.iter().map(|cue| Cue { at: cue.at.min(text.len()), ..cue.clone() }).collect::<Vec<_>>();
        let tokens = self.vocabulary.tokenize(text, &whole.scope.controls, &whole.styles, &cues)?;
        let words = self.timed.then(|| self.vocabulary.words(text, &tokens)).flatten();
        let unit = Unit { text: text.to_owned(), cues, tokens, ..whole.clone() };
        let closed = taken < flow.waiting.len();
        Ok(Some(Draft { whole, unit, words, taken, closed }))
    }

    /// The draft as a request for the loop, to say `until` words of it.
    pub(super) fn request(&self, stream: u64, draft: &Draft, params: &Params, adapter: Option<&str>, alignment: AlignmentType, seed: u64, until: Option<usize>) -> Result<Request> {
        let unit = &draft.unit;
        let ids = unit.tokens.iter().map(|token| token.id).collect::<Vec<_>>();
        let ends = unit.cues.iter().rev().find_map(|cue| match &cue.mark {
            Mark::Styles(styles) => Some(styles),
            Mark::Action(_) => None,
        });
        let ends = ends.unwrap_or(&unit.styles);
        // A unit continues from the one before only when both are said the same way,
        // which the tags for its rate and pitch are part of.
        let prosody = self.vocabulary.prosody(&unit.scope.controls);
        let delivery = |styles: &[Styling]| prosody.iter().map(|tag| tag.name.to_owned()).chain(styles.iter().map(|style| style.name.clone())).collect::<Vec<_>>();
        // The words tell where the take is in its text: for timings, to change the steering
        // where a style opens or closes inside it, and to pause before its last words.
        let timed = matches!(alignment, AlignmentType::Word | AlignmentType::Char) || ends != &unit.styles || until.is_some();
        let timed = timed && draft.words.is_some();
        let steering = self.vocabulary.steering(unit, params.tag_guidance, draft.words.as_deref().filter(|_| timed));
        let guided = steering.guided() && ids.iter().any(|id| self.vocabulary.is_tag(*id));
        Ok(Request {
            stream,
            unit: unit.id,
            text: unit.text.clone(),
            voice: unit.scope.voice.clone(),
            voice_path: self.voices.path(&unit.scope.voice)?,
            adapter: adapter.map(|adapter| (adapter.to_owned(), self.adapters.weights(adapter))),
            opens: delivery(&unit.styles),
            closes: delivery(ends),
            ids: ids.iter().map(|id| *id as i32).collect(),
            plain: guided.then(|| self.vocabulary.plain(&ids)),
            // A take that does not follow its words still has them, for the unit that
            // continues from it to point into.
            words: draft.words.clone().unwrap_or_default(),
            // Every take whose words are known follows them, so that it cannot end before
            // the last of them is said.
            timed: draft.words.is_some(),
            until,
            schedule: steering.later,
            alignment,
            params: Params { tag_guidance: steering.start, ..params.clone() },
            // Each passage of a stream draws its own numbers, repeatably for a given seed.
            seed: (seed.wrapping_add(unit.id).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{Draft, Flow, Next};
    use crate::models::codeclm::shared::Stage;
    use crate::models::{Controls, Progress, Scope, Unit};

    const LEAD: Duration = Duration::from_millis(150);

    fn unit(id: u64, text: &str, continues: bool) -> Unit {
        let scope = Scope { voice: String::new(), language: String::new(), controls: Controls::NEUTRAL, gain: 1.0 };
        Unit { id, text: text.into(), scope, continues, styles: Vec::new(), cues: Vec::new(), tokens: Vec::new() }
    }

    /// Receives `units` and drafts the passage, a word for each whitespace-separated piece.
    fn receive(flow: &mut Flow, units: &[Unit], end_of_input: bool) {
        flow.receive(units, end_of_input);
        let (whole, taken) = flow.merged().unwrap();
        let words = whole.text.split_whitespace().enumerate().map(|(index, _)| (0..0, index)).collect();
        flow.draft = Some(Draft { unit: whole.clone(), whole, words: Some(words), taken, closed: taken < flow.waiting.len() });
    }

    #[test]
    fn a_passage_starts_at_three_words_and_keeps_two_unsaid() {
        let (mut flow, now) = (Flow::default(), Instant::now());
        receive(&mut flow, &[unit(0, "Ala ma ", false)], false);
        assert_eq!(flow.next(now, LEAD), Next::Wait);
        receive(&mut flow, &[unit(1, "kota ", true)], false);
        assert_eq!(flow.next(now, LEAD), Next::Start(Some(1)));
        flow.begin(Some(1));
        assert_eq!((flow.next(now, LEAD), flow.unit()), (Next::Collect, 0));
    }

    #[test]
    fn a_paused_passage_goes_on_with_new_words_shortly_before_its_audio_ends() {
        let (mut flow, now) = (Flow::default(), Instant::now());
        receive(&mut flow, &[unit(0, "Ala ma kota ", false)], false);
        flow.begin(Some(1));
        assert_eq!(flow.collected(Stage::Running, 24_000, 24_000, now).unwrap(), Progress::Rendering);
        assert_eq!(flow.collected(Stage::Paused, 0, 24_000, now).unwrap(), Progress::Rendering);
        assert_eq!(flow.next(now, LEAD), Next::Wait);
        receive(&mut flow, &[unit(1, "i psa ", true)], false);
        assert_eq!(flow.next(now, LEAD), Next::Idle);
        assert_eq!(flow.next(now + Duration::from_millis(900), LEAD), Next::Extend(Some(3)));
        receive(&mut flow, &[], true);
        assert_eq!(flow.next(now, LEAD), Next::Extend(None));
    }

    #[test]
    fn a_passage_ends_where_the_next_chunk_starts_and_its_units_finish_in_order() {
        let (mut flow, now) = (Flow::default(), Instant::now());
        receive(&mut flow, &[unit(0, "Ala. ", false), unit(1, "Ma ", true), unit(2, "Kot. ", false)], false);
        assert_eq!(flow.next(now, LEAD), Next::Start(None));
        flow.begin(None);
        assert_eq!(flow.collected(Stage::Ended, 480, 24_000, now).unwrap(), Progress::Finished);
        assert_eq!(flow.next(now, LEAD), Next::Finish(1));
        flow.finish();
        receive(&mut flow, &[], false);
        assert_eq!((flow.next(now, LEAD), flow.unit()), (Next::Wait, 2));
    }
}
