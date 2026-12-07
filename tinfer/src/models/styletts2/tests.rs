use std::fs;

use super::manifest::Manifest;
use super::postprocessing::alignment;
use super::preprocessing::{StyleTts2Params, diffusion_schedule};
use super::session::continuing_style;
use super::text::{MappedItem, PreparedText, normalize_text, tokenize};
use crate::AlignmentType;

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
    let symbols = ["$", "A", "l", "a", "—", "m", " ", "k", "o", "t", "."];
    assert_eq!(tokenize(&normalized, &symbols), vec![0, 1, 2, 3, 4, 5, 3, 6, 7, 8, 9, 3, 10]);
    assert_eq!(tokenize("a", &["$", "a", "a"]), vec![0, 2]);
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
fn diffusion_schedule_repeats_the_minimum_after_requested_steps() {
    let three = diffusion_schedule(3);
    let start = 3.0_f32.powf(1.0 / 9.0);
    let end = 0.0001_f32.powf(1.0 / 9.0);
    let midpoint = ((start + end) / 2.0).powi(9);
    assert_eq!(three.len(), 6);
    assert!((three[0] - 3.0).abs() < 1e-5);
    assert!((three[1] - midpoint).abs() < 1e-5);
    assert_eq!(&three[2..], &[0.0001; 4]);

    let five = diffusion_schedule(5);
    assert!(five.windows(2).take(4).all(|values| values[0] > values[1]));
    assert_eq!(five[4], 0.0001);
    assert_eq!(five[5], 0.0001);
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
