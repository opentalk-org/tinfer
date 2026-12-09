//! The protocol's own example documents, which together use every element of the profile.

use super::super::{Item, Scope};
use super::assert_split_invariant;
use crate::markup::{Control, Event, Language};

const SIMPLE: &str = include_str!("examples/simple.ssml");
const ADVANCED: &str = include_str!("examples/advanced.ssml");
const EXPRESSIVE: &str = include_str!("examples/expressive.ssml");
const PRONUNCIATION: &str = include_str!("examples/pronunciation.ssml");

fn scopes(items: &[Item]) -> Vec<&Scope> {
    items.iter().filter_map(|item| if let Item::Open { scope, .. } = item { Some(scope) } else { None }).collect()
}

#[test]
fn every_example_parses_at_every_split_point() {
    for example in [SIMPLE, ADVANCED, EXPRESSIVE, PRONUNCIATION] {
        let items = assert_split_invariant(example);
        let opens = items.iter().filter(|item| matches!(item, Item::Open { .. })).count();
        let closes = items.iter().filter(|item| matches!(item, Item::Close { .. })).count();
        assert_eq!(opens, closes);
    }
}

#[test]
fn examples_yield_their_elements() {
    let advanced = assert_split_invariant(ADVANCED);
    assert!(matches!(scopes(&advanced)[0], Scope::Speak { language: Some(Language::Detect) }));
    assert!(scopes(&advanced).iter().any(
        |scope| matches!(scope, Scope::Control(Control::Options { schema, value }) if schema == "urn:speech:provider:vocu:1" && value["randomSeed"] == -1)
    ));
    assert!(
        advanced
            .iter()
            .any(|item| matches!(item, Item::Event { event: Event::Action(action), .. } if action.text.as_deref() == Some("hmm")))
    );

    let expressive = assert_split_invariant(EXPRESSIVE);
    let speakers =
        scopes(&expressive).into_iter().filter_map(|scope| if let Scope::Turn { speaker } = scope { Some(speaker.as_str()) } else { None });
    assert_eq!(speakers.collect::<Vec<_>>(), ["alice", "bob"]);
    assert!(expressive.iter().any(|item| matches!(item, Item::Event { event: Event::Pause { .. }, .. })));

    let pronunciation = assert_split_invariant(PRONUNCIATION);
    assert!(
        scopes(&pronunciation).iter().any(|scope| matches!(scope, Scope::Control(Control::Substitute(alias)) if alias == "one US dollar"))
    );
}
