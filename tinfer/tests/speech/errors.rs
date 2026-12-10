use tinfer::server::pb::input_event::Event as Input;
use tinfer::server::pb::{self, Empty};
use tonic::Code;

use crate::common;
use crate::support::{Incremental, OPEN, Server, config, document};

async fn unary_error(server: &mut Server, config: pb::Config, ssml: &str) -> Code {
    server.client.synthesize(pb::Request { config: Some(config), ssml: ssml.into() }).await.unwrap_err().code()
}

#[tokio::test]
async fn unsupported_and_invalid_requests_fail_before_generation() {
    let mut server = Server::start().await;
    let hello = document("Hello");
    let cases = [
        (pb::Config { model: "tinfer/missing".into(), ..config() }, hello.clone(), Code::NotFound),
        (pb::Config { default_voice: None, ..config() }, hello.clone(), Code::InvalidArgument),
        (pb::Config { extensions: Some(prost_types::Struct { fields: [("other.v1".to_owned(), prost_types::Value::default())].into() }), ..config() }, hello.clone(), Code::Unimplemented),
        (pb::Config { annotations: vec!["character".into()], ..config() }, hello.clone(), Code::Unimplemented),
        (pb::Config { annotations: vec!["word".into(), "phoneme".into()], ..config() }, hello.clone(), Code::Unimplemented),
        (pb::Config { required_features: vec!["tts.style".into()], ..config() }, hello.clone(), Code::Unimplemented),
        (config(), document("<prosody rate=\"80%\">x</prosody>"), Code::Unimplemented),
        (config(), document("<prosody rate=\"fast\">x</prosody>"), Code::InvalidArgument),
        (config(), document("<emphasis strength=\"0.8\">x</emphasis>"), Code::Unimplemented),
        (config(), document("<spell>x</spell>"), Code::Unimplemented),
        (config(), document("<break strength=\"weak\"/>"), Code::InvalidArgument),
        (config(), document("<break time=\"31s\"/>"), Code::Unimplemented),
        (config(), document("<break time=\"1s-30001ms\"/>"), Code::Unimplemented),
        (config(), document("<turn voice=\"tinfer/nobody\">x</turn>"), Code::InvalidArgument),
        (config(), document("<turn prompt=\"an old man\">x</turn>"), Code::Unimplemented),
        (config(), document("<lang xml:lang=\"und\">x</lang>"), Code::Unimplemented),
        (config(), document("Fine.<style name=\"calm\">x</style>"), Code::Unimplemented),
        (config(), document("<turn voice=\"quiet\">x</turn>"), Code::InvalidArgument),
        (config(), document("<lang xml:lang=\"de-DE\">x</lang>"), Code::Unimplemented),
        (config(), format!("{OPEN}unclosed"), Code::InvalidArgument),
    ];
    for (config, ssml, code) in cases {
        assert_eq!(unary_error(&mut server, config.clone(), &ssml).await, code, "{config:?} {ssml}");
    }
    server.stop().await;
}

#[tokio::test]
async fn unsafe_flush_and_sequence_gaps_fail_the_stream() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(&format!("{OPEN}<turn vo")).await;
    call.send(Input::Flush(Empty {})).await;
    assert_eq!(call.events().await.unwrap_err().code(), Code::FailedPrecondition);

    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(&format!("{OPEN}Pay <sub alias=\"one dollar\">$")).await;
    call.send(Input::Flush(Empty {})).await;
    assert_eq!(call.events().await.unwrap_err().code(), Code::FailedPrecondition);

    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(OPEN).await;
    call.send(Input::Finish(Empty {})).await;
    assert_eq!(call.events().await.unwrap_err().code(), Code::InvalidArgument);
    server.stop().await;
}

#[tokio::test]
async fn a_client_that_stops_reading_fails_with_resource_exhausted() {
    let mut settings = common::config(vec![common::stub_model()]);
    settings.grpc.max_output_bytes = 4_096;
    let mut server = Server::with(settings).await;
    let text = "Lorem ipsum dolor sit amet. ".repeat(400);
    let mut output =
        server.client.synthesize_stream(pb::Request { config: Some(config()), ssml: document(&text) }).await.unwrap().into_inner();
    tokio::time::sleep(std::time::Duration::from_millis(500)).await;

    let mut status = None;
    while status.is_none() {
        match output.message().await {
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(error) => status = Some(error.code()),
        }
    }
    assert_eq!(status, Some(Code::ResourceExhausted));
    server.stop().await;
}
