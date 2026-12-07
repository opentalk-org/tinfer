use tinfer::server::pb::{self, output_event::Event};

use crate::support::{Server, annotations, config, document, source};

#[tokio::test]
async fn unary_returns_audio_and_annotations_mapped_to_the_document() {
    let mut server = Server::start().await;
    let ssml = document("Hi &amp; <voice name=\"quiet\">yo</voice><mark name=\"end\"/>");
    let config = pb::Config { annotations: vec!["word".into()], ..config() };

    let result = server.client.synthesize(pb::Request { config: Some(config), ssml: ssml.clone() }).await.unwrap().into_inner();

    let output = result.ready.unwrap().effective_config.unwrap().output.unwrap();
    assert_eq!((output.codec.as_str(), output.sample_rate_hz, output.framing.as_str()), ("pcm", Some(24_000), "byte_stream"));
    let Some(pb::result::AudioOutput::Audio(audio)) = result.audio_output else { panic!("expected byte audio") };
    let end = result.end.unwrap();
    assert_eq!(end.duration_us, Some(audio.len() as u64 / 2 * 1_000_000 / 24_000));
    let items = result.annotations.unwrap().items;
    let words = items.iter().filter(|item| item.kind == "word").collect::<Vec<_>>();
    assert_eq!(words.iter().map(|item| item.value.as_str()).collect::<String>(), "Hiyo");
    for word in &words {
        assert_eq!(source(&ssml, &word.sources[0]), word.value);
        assert_eq!(word.time_origin, "utterance");
    }
    let mark = items.iter().find(|item| item.kind == "mark").unwrap();
    assert_eq!((mark.value.as_str(), source(&ssml, &mark.sources[0]).as_str()), ("end", "<mark name=\"end\"/>"));
    assert_eq!(mark.start_us, end.duration_us);
    server.stop().await;
}

#[tokio::test]
async fn server_stream_orders_ready_audio_breaks_and_end() {
    let mut server = Server::start().await;
    let ssml = document("<p>One.</p><break time=\"100ms\"/><p>Two.</p>");
    let config = pb::Config { annotations: vec!["break".into()], ..config() };

    let mut output = server.client.synthesize_stream(pb::Request { config: Some(config), ssml: ssml.clone() }).await.unwrap().into_inner();
    let mut events = Vec::new();
    while let Some(event) = output.message().await.unwrap() {
        events.push(event.event.unwrap());
    }

    assert!(matches!(events.first(), Some(Event::Ready(_))));
    assert!(matches!(events.last(), Some(Event::End(end)) if !end.cancelled && end.completion_evidence == "generated"));
    let pause = annotations(&events).into_iter().find(|item| item.kind == "break").unwrap();
    assert_eq!(pause.end_us.unwrap() - pause.start_us.unwrap(), 100_000);
    assert_eq!(source(&ssml, &pause.sources[0]), "<break time=\"100ms\"/>");
    server.stop().await;
}

#[tokio::test]
async fn capabilities_describe_the_supported_subset() {
    let mut server = Server::start().await;
    let capabilities = server.client.get_capabilities(config()).await.unwrap().into_inner();

    assert!(capabilities.features.iter().any(|feature| feature.id == "ssml.mark" && feature.implementation == "native"));
    let constraints = capabilities.constraints.unwrap();
    assert!(constraints.fields.contains_key("limits"));
    assert!(constraints.fields.contains_key("clear_pending"));
    server.stop().await;
}
