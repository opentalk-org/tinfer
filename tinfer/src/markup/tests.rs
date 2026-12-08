use super::{Action, Control, Event, Feature, Input, Resolution, Style, match_language};
use crate::{Error, ModelInfo};

fn styled(name: &str) -> Input {
    Input::Open(Control::Style(Style { name: Some(name.into()), strength: None, prompt: None, preset: None, reference: None }))
}

#[test]
fn a_style_or_an_action_must_be_one_the_model_lists() {
    let info = ModelInfo {
        model_id: "m".into(),
        supported_languages: vec!["pl".into()],
        default_language: "pl".into(),
        sample_rate: 24_000,
        features: vec![Feature::Style, Feature::Action],
        styles: vec!["whispering".into()],
        actions: vec!["laughter".into()],
    };
    let resolution = Resolution::new(&info, &[]);
    let action = |kind: &str| Input::Event(Event::Action(Action { kind: kind.into(), prompt: None, text: None, phonemes: None }));
    assert!(resolution.check(&[styled("whispering"), Input::Close, action("laughter")]).is_ok());
    let refused = |input: Input| matches!(resolution.check(&[input]), Err(Error::Unsupported { message, .. }) if message.contains("renders the"));
    assert!(refused(styled("cheerful")) && refused(action("laugh")));
}

#[test]
fn tags_match_model_languages_by_case_and_primary_subtag() {
    let languages = ["en-us".to_owned(), "pl".to_owned()];
    assert_eq!(match_language(&languages, "en-US").as_deref(), Some("en-us"));
    assert_eq!(match_language(&languages, "pl-PL").as_deref(), Some("pl"));
    assert_eq!(match_language(&languages, "en-GB"), None);
    assert_eq!(match_language(&languages, "de"), None);
}
