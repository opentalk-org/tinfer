//! Turns windows of a take's frames into the audio a step hands out.

use super::native::{HOP, Network};
use super::runner::Runner;
use super::sampling::frame_codes;
use super::take::{Take, Window};
use crate::Result;

/// Windows one codec call decodes, and the most frames in one.
pub(super) const CODEC_WINDOWS: usize = 8;
pub(super) const CODEC_FRAMES: usize = 96;
/// Samples a take's audio fades in and out over, so it starts and ends without a click.
const FADE_IN: usize = 720;
const FADE_OUT: usize = 360;

impl Runner {
    /// Decodes each window and returns the samples it hands out, faded in at a take's start
    /// and out at its end.
    pub fn decode(&mut self, network: &Network, windows: &[(&Take, &Window)]) -> Result<Vec<Vec<f32>>> {
        let mut audio = Vec::with_capacity(windows.len());
        for group in windows.chunks(CODEC_WINDOWS) {
            let frames = group.iter().map(|(_, window)| window.decoded.len()).max().expect("a group has a window").next_multiple_of(8);
            assert!(frames <= CODEC_FRAMES, "a codec window of {frames} frames");
            // A window shorter than the group's longest repeats its last frame; the repeats
            // lie after everything it hands out.
            let codes = group
                .iter()
                .flat_map(|(take, window)| {
                    (0..frames).flat_map(|frame| frame_codes(&take.rows, (window.decoded.start + frame).min(window.decoded.end - 1)))
                })
                .collect::<Vec<_>>();
            let decoded = network.codec.decode(&mut self.gpu, &codes, group.len(), frames)?;
            for ((take, window), samples) in group.iter().zip(decoded.chunks_exact(frames * HOP)) {
                let first = (window.sent.start - window.decoded.start) * HOP;
                let mut chunk = samples[first..first + window.sent.len() * HOP].to_vec();
                if take.emitted == 0 {
                    chunk.iter_mut().take(FADE_IN).enumerate().for_each(|(index, sample)| *sample *= index as f32 / FADE_IN as f32);
                }
                if window.last {
                    chunk.iter_mut().rev().take(FADE_OUT).enumerate().for_each(|(index, sample)| *sample *= index as f32 / FADE_OUT as f32);
                }
                audio.push(chunk);
            }
        }
        Ok(audio)
    }
}
