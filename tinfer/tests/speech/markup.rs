use tinfer::server::pb;
use tinfer::server::pb::output_event::Event;
use tonic::Code;

use crate::support::{Incremental, OPEN, Server, config, document, source};

#[tokio::test]
async fn substitutions_turns_and_pause_ranges_render_natively() {
    let mut server = Server::start().await;
    let ssml = document(
        "<tts:turn speaker=\"quiet\">Hi.</tts:turn><tts:pause min=\"100ms\" max=\"300ms\"/>Pay <sub alias=\"one dollar\">$1</sub> now.",
    );
    let config = pb::Config { annotations: vec!["word".into(), "break".into()], ..config() };

    let result = server.client.synthesize(pb::Request { config: Some(config), ssml: ssml.clone() }).await.unwrap().into_inner();

    let items = result.annotations.unwrap().items;
    let words = items.iter().filter(|item| item.kind == "word").collect::<Vec<_>>();
    assert_eq!(words.iter().map(|item| item.value.as_str()).collect::<String>(), "HiPayonedollarnow");
    let substituted = words.iter().filter(|item| source(&ssml, &item.sources[0]) == "<sub alias=\"one dollar\">$1</sub>");
    assert_eq!(substituted.map(|item| item.value.as_str()).collect::<String>(), "onedollar");
    let pause = items.iter().find(|item| item.kind == "break").unwrap();
    assert_eq!(pause.end_us.unwrap() - pause.start_us.unwrap(), 200_000);
    assert_eq!(source(&ssml, &pause.sources[0]), "<tts:pause min=\"100ms\" max=\"300ms\"/>");
    server.stop().await;
}

#[tokio::test]
async fn a_turn_speaks_with_its_speaker_and_restores_the_voice() {
    let mut server = Server::start().await;
    let config = pb::Config { output: None, ..config() };
    let loudest = async |server: &mut Server, body: &str| {
        let request = pb::Request { config: Some(config.clone()), ssml: document(body) };
        let result = server.client.synthesize(request).await.unwrap().into_inner();
        let Some(pb::result::AudioOutput::Audio(audio)) = result.audio_output else { panic!("expected audio") };
        audio.chunks_exact(2).map(|sample| i16::from_le_bytes([sample[0], sample[1]]).unsigned_abs()).max().unwrap()
    };

    let plain = loudest(&mut server, "Hello there.").await;
    let turn = loudest(&mut server, "<tts:turn speaker=\"quiet\">Hello there.</tts:turn>").await;
    let restored = loudest(&mut server, "<tts:turn speaker=\"quiet\">Hi.</tts:turn>Hello there.").await;
    assert!(turn < plain, "{turn} < {plain}");
    assert_eq!(restored, plain);
    server.stop().await;
}

#[tokio::test]
async fn unsupported_scopes_fail_at_their_start_tag() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    let Event::Ready(_) = call.output.message().await.unwrap().unwrap().event.unwrap() else { panic!("expected ready") };
    call.chunk(&format!("{OPEN}Hello <tts:style name=\"calm\">Hel")).await;

    let status = call.events().await.unwrap_err();
    assert_eq!(status.code(), Code::Unimplemented);
    assert!(status.message().contains("tts.style"), "{}", status.message());
    assert!(status.message().contains(&format!("SSML byte {}", OPEN.len() + "Hello ".len())), "{}", status.message());
    server.stop().await;
}
