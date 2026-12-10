use tinfer::server::pb::{self, output_event::Event};

use crate::support::{Server, annotations, config, document, group, source};

#[tokio::test]
async fn unary_returns_audio_and_annotations_mapped_to_the_document() {
    let mut server = Server::start().await;
    let ssml = document("Hi &amp; <turn voice=\"tinfer/quiet\">yo</turn><mark name=\"end\"/>");
    let config = pb::Config { annotations: vec!["word".into()], ..config() };

    let result = server.client.synthesize(pb::Request { config: Some(config), ssml: ssml.clone() }).await.unwrap().into_inner();

    let output = result.ready.unwrap().effective_config.unwrap().output.unwrap();
    assert_eq!((output.codec.as_str(), output.sample_rate_hz, output.framing.as_str()), ("pcm", Some(24_000), "byte_stream"));
    let Some(pb::result::AudioOutput::Audio(audio)) = result.audio_output else { panic!("expected byte audio") };
    let end = result.end.unwrap();
    assert_eq!(end.duration_us, Some(audio.len() as u64 / 2 * 1_000_000 / 24_000));
    let words = group(&result.annotations, "word");
    assert_eq!((words.provenance.as_str(), words.time_origin.as_str()), ("native", "utterance"));
    assert_eq!(words.items.iter().map(|item| item.value.as_str()).collect::<String>(), "Hiyo");
    for word in &words.items {
        assert_eq!(source(&ssml, &word.sources[0]), word.value);
    }
    let marks = group(&result.annotations, "mark");
    assert_eq!((marks.provenance.as_str(), marks.time_origin.as_str()), ("compiler", "utterance"));
    let mark = &marks.items[0];
    assert_eq!((mark.value.as_str(), source(&ssml, &mark.sources[0]).as_str()), ("end", "<mark name=\"end\"/>"));
    assert_eq!(mark.start_us, end.duration_us);
    server.stop().await;
}

#[tokio::test]
async fn server_stream_orders_ready_audio_breaks_and_end() {
    let mut server = Server::start().await;
    let ssml = document("One.<break time=\"100ms\"/>Two.");
    let config = pb::Config { annotations: vec!["break".into()], ..config() };

    let mut output = server.client.synthesize_stream(pb::Request { config: Some(config), ssml: ssml.clone() }).await.unwrap().into_inner();
    let mut events = Vec::new();
    while let Some(event) = output.message().await.unwrap() {
        events.push(event.event.unwrap());
    }

    assert!(matches!(events.first(), Some(Event::Ready(_))));
    assert!(matches!(events.last(), Some(Event::End(end)) if !end.cancelled && end.completion_evidence == "generated"));
    let pause = annotations(&events, "break").remove(0);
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

#[tokio::test]
async fn output_is_any_format_the_server_produces_and_nothing_else() {
    let mut server = Server::start().await;
    let format = |codec: &str, container: &str, rate, bit_rate_bps| pb::AudioFormat {
        codec: codec.into(),
        container: container.into(),
        sample_rate_hz: rate,
        bit_rate_bps,
        ..Default::default()
    };
    let opus = pb::Config { output: Some(format("opus", "ogg", Some(48_000), Some(64_000))), ..config() };
    let mut output = server.client.synthesize_stream(pb::Request { config: Some(opus), ssml: document("Hi there") }).await.unwrap().into_inner();
    let mut audio = Vec::new();
    while let Some(event) = output.message().await.unwrap() {
        if let Event::Audio(bytes) = event.event.unwrap() {
            audio.extend(bytes);
        }
    }
    assert_eq!(&audio[..4], b"OggS");

    let slower = pb::Config { output: Some(format("pcm", "raw", Some(16_000), None)), ..config() };
    let result = server.client.synthesize(pb::Request { config: Some(slower), ssml: document("Hi there") }).await.unwrap().into_inner();
    let Some(pb::result::AudioOutput::Audio(audio)) = result.audio_output else { panic!("expected byte audio") };
    let seconds = result.end.unwrap().duration_us.unwrap() as f64 / 1e6;
    assert!((audio.len() as f64 / 2.0 / 16_000.0 - seconds).abs() < 0.01, "audio is at the asked rate");

    for refused in [format("opus", "ogg", None, Some(64_000)), format("opus", "raw", Some(48_000), Some(64_000)), format("mp3", "mp3", Some(44_100), Some(100_000))] {
        let request = pb::Request { config: Some(pb::Config { output: Some(refused), ..config() }), ssml: document("Hi") };
        assert_eq!(server.client.synthesize(request).await.unwrap_err().code(), tonic::Code::Unimplemented);
    }
    server.stop().await;
}
