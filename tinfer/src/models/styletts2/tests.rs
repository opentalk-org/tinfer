use std::fs;
use std::time::Duration;

use super::controls::{check_duration, fitted_frames, pitch_factor, unit_frames};
use super::manifest::Manifest;
use super::postprocessing::alignment;
use super::preprocessing::{StyleTts2Params, diffusion_schedule, gaussian};
use super::session::continuing_style;
use super::text::{MappedItem, PreparedText, normalize_text};
use super::tokens::{Vocabulary, from_symbols};
use super::utterance::{Carry, Utterance, frames_per_token};
use crate::AlignmentType;
use crate::gpu::RowRanges;
use crate::models::Controls;

#[test]
fn every_model_setting_is_explicit() {
    assert!(serde_json::from_value::<StyleTts2Params>(serde_json::json!({})).is_err());
    let params: StyleTts2Params = serde_json::from_value(serde_json::json!({
        "use_diffusion": true,
        "phonemized": false,
        "embedding_scale": 1.0,
        "diffusion_steps": 5,
        "style_interpolation_factor": 0.7,
        "alpha": 0.3,
        "beta": 0.7,
        "speed": 1.0,
        "seed": null,
        "apply_text_normalization": "auto"
    }))
    .unwrap();
    assert!(params.use_diffusion);
    assert!(!params.phonemized);
    assert_eq!(params.diffusion_steps, 5);
    assert_eq!((params.alpha, params.beta, params.speed), (0.3, 0.7, 1.0));
}

#[test]
fn normalization_is_language_agnostic_and_tokens_follow_the_exported_vocabulary() {
    let normalized = normalize_text("  Ala—ma (kota)  ");
    assert_eq!(normalized, "Ala—ma kota.");
    let ids = |text: &str, symbols: &[&str]| {
        let symbols = symbols.iter().map(|symbol| symbol.to_string()).collect::<Vec<_>>();
        from_symbols(text, &Vocabulary::new(&symbols)).into_iter().map(|token| token.id).collect::<Vec<_>>()
    };
    let symbols = ["$", "A", "l", "a", "—", "m", " ", "k", "o", "t", "."];
    assert_eq!(ids(&normalized, &symbols), vec![1, 2, 3, 4, 5, 3, 6, 7, 8, 9, 3, 10]);
    assert_eq!(ids("a", &["$", "a", "a"]), vec![2]);
}

#[test]
fn manifest_indexes_voices_without_reading_them() {
    let root = std::env::temp_dir().join(format!("tinfer-styletts2-manifest-{}", std::process::id()));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).unwrap();
    fs::write(
        root.join("model.toml"),
        r#"architecture_id = "styletts2-istftnet-v1"
sample_rate = 24000
default_language = "pl"
supported_languages = ["pl", "en"]
symbols = ["$", "a", "a"]
"#,
    )
    .unwrap();
    fs::create_dir(root.join("voices")).unwrap();
    fs::write(root.join("voices/alice.tinf"), b"not-read-during-manifest-load").unwrap();

    let manifest = Manifest::load(&root).unwrap();

    assert_eq!(manifest.architecture_id, "styletts2-istftnet-v1");
    assert_eq!(manifest.voices["alice"], root.join("voices/alice.tinf"));
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn diffusion_schedule_spans_the_requested_steps() {
    let three = diffusion_schedule(3);
    let start = 3.0_f32.powf(1.0 / 9.0);
    let end = 0.0001_f32.powf(1.0 / 9.0);
    let midpoint = ((start + end) / 2.0).powi(9);
    assert_eq!(three.len(), 3);
    assert!((three[0] - 3.0).abs() < 1e-5);
    assert!((three[1] - midpoint).abs() < 1e-5);
    assert_eq!(three[2], 0.0001);

    let five = diffusion_schedule(5);
    assert_eq!(five.len(), 5);
    assert!(five.windows(2).all(|values| values[0] > values[1]));
    assert_eq!(five[4], 0.0001);
}

#[test]
fn alignment_spans_are_byte_ranges_of_the_unit_text() {
    let original = "Zażółć, jaźń.";
    let words = [(0, "Zażółć".len(), 6), ("Zażółć".len(), "Zażółć, ".len(), 0), ("Zażółć, ".len(), original.len(), 5)];
    let text = PreparedText {
        phonemes: "zaʐuw jaʑɲ.".into(),
        mapping: words
            .iter()
            .map(|(start, end, phoneme_count)| MappedItem { original_start: *start, original_end: *end, phoneme_count: *phoneme_count })
            .collect(),
    };
    let durations = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];

    for kind in [AlignmentType::Word, AlignmentType::Char] {
        for item in alignment(kind, original, &text, &durations).unwrap().items {
            assert_eq!(&original[item.span.clone()], item.item);
        }
    }
    let phonemes = alignment(AlignmentType::Phoneme, original, &text, &durations).unwrap().items;
    assert_eq!(phonemes.len(), 11);
    assert!(phonemes[..6].iter().all(|item| original[item.span.clone()] == *"Zażółć"));
    assert!(phonemes[6..].iter().all(|item| original[item.span.clone()] == *"jaźń."));
}

#[test]
fn style_continuity_does_not_cross_a_voice_switch() {
    let previous = Some(("anna".to_owned(), vec![0.5; 4]));

    assert_eq!(continuing_style(&previous, "anna"), Some([0.5; 4].as_slice()));
    assert_eq!(continuing_style(&previous, "olek"), None);
}

#[test]
fn durations_round_at_the_unit_speed_to_at_least_one_frame() {
    assert_eq!(frames_per_token(&[1.2, 2.6, 0.2, -3.0], 1.0), vec![1, 3, 1, 1]);
    assert_eq!(frames_per_token(&[1.6, 2.4, 9.0], 2.0), vec![1, 1, 5]);
}

/// Utterances whose token `t` stands for the value `first + t`, so a window reads as values.
struct Values {
    pool: RowRanges,
    /// Per utterance: its first pool row, its tokens, and the value of its first token.
    firsts: Vec<(usize, usize, f32)>,
}

impl Values {
    fn new() -> Self {
        let pool = RowRanges::new(1000);
        pool.add_page(0);
        Self { pool, firsts: Vec::new() }
    }

    fn utterance(&mut self, first: f32, durations: &[i32], carry: Carry) -> Utterance {
        let rows = self.pool.allocate(durations.len());
        self.firsts.push((rows.start, rows.count, first));
        Utterance::new(rows, durations, vec![0.0; 128], vec![0.0; 128], 1.0, carry)
    }

    /// The value of each window frame; silent frames read 0.
    fn window(&self, utterance: &Utterance) -> Vec<f32> {
        let value = |row: i32| {
            let row = usize::try_from(row).ok()?;
            let (start, _, first) = self.firsts.iter().rev().find(|(start, count, _)| (*start..start + count).contains(&row))?;
            Some(first + (row - start) as f32)
        };
        utterance.window().rows.into_iter().map(|row| value(row).unwrap_or(0.0)).collect()
    }
}

#[test]
fn windows_stay_within_the_unit_and_only_the_phase_crosses_units() {
    let mut values = Values::new();
    let mut first = values.utterance(1.0, &[1, 2, 200], Carry::first(5));
    let window = first.window();
    assert_eq!(&values.window(&first)[..4], &[1.0, 2.0, 2.0, 3.0], "a unit's first window starts at its first frame");
    assert_eq!((window.core, window.seed), ([0, 128], 5));
    first.cursor += 128;
    let window = first.window();
    assert_eq!(window.core, [101, 75], "the last window ends at the unit's last frame");
    assert!(values.window(&first).iter().all(|value| *value == 3.0));
    assert_eq!(window.seed, 5 + 27 * 600 * 9);
    assert!(first.completes());
    first.carry.phase = [0.5; 9];
    first.cursor += 75;

    let carry = first.finish();
    assert_eq!(values.pool.free_rows(), 1000, "a finished unit returns every row");
    let second = values.utterance(10.0, &[2, 3], carry);
    let window = second.window();
    let rows = values.window(&second);
    assert_eq!(&rows[..5], &[10.0, 10.0, 11.0, 11.0, 11.0]);
    assert!(rows[5..].iter().all(|value| *value == 11.0), "a unit shorter than a window ends on its last token");
    assert_eq!(window.core, [0, 5]);
    assert_eq!(second.carry.phase, [0.5; 9]);
    assert_eq!(window.seed, 5 + 203 * 600 * 9, "the noise counts samples from the stream's first unit");
}

#[test]
fn markup_controls_scale_durations_and_pitch() {
    let controls = |change: fn(&mut Controls)| {
        let mut controls = Controls::NEUTRAL;
        change(&mut controls);
        controls
    };
    assert_eq!(fitted_frames(&[1.0, 3.0, 0.0, 4.0], Duration::from_millis(500)), vec![3, 7, 1, 9]);
    assert_eq!(fitted_frames(&[1.0, 1.0, 1.0], Duration::from_millis(125)), vec![2, 2, 1], "remainders go to the largest shares");
    assert_eq!(fitted_frames(&[2.0, 2.0], Duration::from_millis(10)), vec![1, 1], "every token keeps one frame");
    let fitted = controls(|controls| (controls.duration, controls.tolerance) = (Some(Duration::from_millis(500)), Some(Duration::from_millis(10))));
    assert!(check_duration(&fitted, 10).is_ok());
    assert!(check_duration(&fitted, 30).is_err(), "31 frames cannot fit 500 ms");
    assert!(check_duration(&controls(|controls| controls.duration = Some(Duration::from_millis(10))), 30).is_ok(), "without tolerance the target is soft");
    assert_eq!(unit_frames(&[2.0, 4.0], 1.0, &controls(|controls| controls.rate = 2.0)), vec![1, 2]);
    assert!((pitch_factor(&controls(|controls| controls.pitch = 12.0)) - 2.0).abs() < 1e-6);
}

#[test]
fn every_seed_gives_standard_normal_noise() {
    for seed in [0, 1, u64::MAX] {
        let noise = gaussian(seed, 4096);
        let mean = noise.iter().sum::<f32>() / 4096.0;
        let variance = noise.iter().map(|value| (value - mean).powi(2)).sum::<f32>() / 4096.0;
        assert!(mean.abs() < 0.1 && (variance - 1.0).abs() < 0.1, "seed {seed}: mean {mean}, variance {variance}");
    }
}
