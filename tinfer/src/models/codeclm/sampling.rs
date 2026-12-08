//! Sampling a row of codes from its logits, and the delay pattern the rows follow: codebook
//! `c` starts `c` rows late, holding the begin code until then, and the stream ends a fixed
//! number of rows after the first codebook samples the end code, so the others catch up.

use super::native::{BEGIN_CODE, CODEBOOK_SIZE, CODEBOOKS, END_CODE};

/// Rows generated after the first codebook's end code.
const TAIL_ROWS: usize = CODEBOOKS - 2;

/// A stream's own random numbers, so its samples do not depend on what else is in the batch.
pub(super) struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// SplitMix64, as a uniform in [0, 1).
    fn uniform(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((value ^ (value >> 31)) >> 40) as f32 / (1u64 << 24) as f32
    }
}

fn likeliest(logits: &[f32]) -> usize {
    logits.iter().enumerate().max_by(|left, right| left.1.total_cmp(right.1)).expect("a codebook has codes").0
}

/// One code from a codebook's logits: among the `top_k` likeliest, in proportion to their
/// probability at `temperature`.
fn sample_code(logits: &[f32], temperature: f32, top_k: usize, random: &mut Random) -> usize {
    if temperature <= 1e-5 {
        return likeliest(logits);
    }
    let mut order = (0..logits.len()).collect::<Vec<_>>();
    let kept = top_k.min(order.len());
    order.select_nth_unstable_by(kept - 1, |left, right| logits[*right].total_cmp(&logits[*left]));
    let top =
        logits[order[..kept].iter().copied().max_by(|left, right| logits[*left].total_cmp(&logits[*right])).expect("kept is positive")];
    let weights = order[..kept].iter().map(|index| ((logits[*index] - top) / temperature).exp()).collect::<Vec<_>>();
    let mut remaining = random.uniform() * weights.iter().sum::<f32>();
    for (index, weight) in order[..kept].iter().zip(&weights) {
        remaining -= weight;
        if remaining < 0.0 {
            return *index;
        }
    }
    order[kept - 1]
}

/// A row of codes from `[8 × 1026]` logits.
pub(super) fn sample_row(logits: &[f32], temperature: f32, top_k: usize, random: &mut Random) -> [i32; CODEBOOKS] {
    std::array::from_fn(|codebook| sample_code(&logits[codebook * CODEBOOK_SIZE..][..CODEBOOK_SIZE], temperature, top_k, random) as i32)
}

/// Where a stream is in the delay pattern.
#[derive(Default)]
pub(super) struct Delay {
    /// Rows accepted so far, up to the number of codebooks.
    started: usize,
    /// Rows left after the end code; none before it.
    tail: Option<usize>,
}

impl Delay {
    /// Fits a sampled row to the pattern, and whether the stream goes on after it.
    pub fn accept(&mut self, mut row: [i32; CODEBOOKS]) -> ([i32; CODEBOOKS], bool) {
        if self.started < CODEBOOKS {
            row[self.started + 1..].fill(BEGIN_CODE);
            self.started += 1;
            return (row, true);
        }
        match self.tail {
            Some(left) => {
                self.tail = Some(left - 1);
                (row, left > 1)
            }
            None => {
                if row[0] == END_CODE {
                    self.tail = Some(TAIL_ROWS);
                }
                (row, true)
            }
        }
    }
}

/// The frames complete in `rows` delayed rows: frame `t` takes codebook `c` from row `t + c`.
pub(super) fn frames(rows: usize) -> usize {
    rows.saturating_sub(CODEBOOKS - 1)
}

/// Frame `frame`'s codes, with the pattern's begin and end codes clamped to audio codes.
pub(super) fn frame_codes(rows: &[[i32; CODEBOOKS]], frame: usize) -> [i32; CODEBOOKS] {
    std::array::from_fn(|codebook| rows[frame + codebook][codebook].min(BEGIN_CODE - 1))
}

#[cfg(test)]
mod tests {
    use super::{Delay, Random, frame_codes, frames, sample_row};
    use crate::models::codeclm::native::{BEGIN_CODE, CODEBOOK_SIZE, CODEBOOKS, END_CODE};

    #[test]
    fn codebooks_start_one_row_after_another() {
        let mut delay = Delay::default();
        let (first, _) = delay.accept([7; CODEBOOKS]);
        let (second, _) = delay.accept([7; CODEBOOKS]);
        assert_eq!(first, [7, BEGIN_CODE, BEGIN_CODE, BEGIN_CODE, BEGIN_CODE, BEGIN_CODE, BEGIN_CODE, BEGIN_CODE]);
        assert_eq!(second[..3], [7, 7, BEGIN_CODE]);
    }

    #[test]
    fn the_stream_ends_six_rows_after_the_end_code() {
        let mut delay = Delay::default();
        let mut rows = 0;
        let mut live = true;
        while live {
            let code = if rows == 20 { END_CODE } else { 3 };
            live = delay.accept([code; CODEBOOKS]).1;
            rows += 1;
        }
        // Rows 0..=20, then six more: the frames are the 20 before the end code.
        assert_eq!((rows, frames(rows)), (27, 20));
    }

    #[test]
    fn a_frame_reads_each_codebook_from_its_own_row() {
        let rows = (0..10).map(|row| std::array::from_fn(|codebook| (row * 10 + codebook) as i32)).collect::<Vec<[i32; CODEBOOKS]>>();
        assert_eq!(frame_codes(&rows, 2), [20, 31, 42, 53, 64, 75, 86, 97]);
    }

    #[test]
    fn zero_temperature_takes_the_likeliest_code_and_top_one_too() {
        let mut logits = vec![0.0f32; CODEBOOKS * CODEBOOK_SIZE];
        for codebook in 0..CODEBOOKS {
            logits[codebook * CODEBOOK_SIZE + 100 + codebook] = 5.0;
        }
        let expected: [i32; CODEBOOKS] = std::array::from_fn(|codebook| 100 + codebook as i32);
        assert_eq!(sample_row(&logits, 0.0, 50, &mut Random::new(1)), expected);
        assert_eq!(sample_row(&logits, 0.8, 1, &mut Random::new(1)), expected);
    }

    #[test]
    fn sampling_stays_within_the_top_codes_and_repeats_with_its_seed() {
        let logits = (0..CODEBOOKS * CODEBOOK_SIZE).map(|index| (index % CODEBOOK_SIZE) as f32 * 0.01).collect::<Vec<_>>();
        let row = sample_row(&logits, 1.0, 5, &mut Random::new(9));
        assert!(row.iter().all(|code| *code >= CODEBOOK_SIZE as i32 - 5));
        assert_eq!(row, sample_row(&logits, 1.0, 5, &mut Random::new(9)));
    }
}
