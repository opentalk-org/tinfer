use tinfer::server::pb::input_event::Event as Input;
use tinfer::server::pb::output_event::Event;
use tinfer::server::pb::{self, Empty};

use crate::support::{Incremental, OPEN, Server, config};

#[tokio::test]
async fn incremental_chunks_split_markup_and_flushes_are_ordered_barriers() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, pb::Config { manual_flush: true, ..config() }).await.unwrap();
    let Event::Ready(ready) = call.output.message().await.unwrap().unwrap().event.unwrap() else { panic!("expected ready") };
    assert!(ready.generation_id.starts_with("tinfer-"));

    call.chunk(&OPEN[..10]).await;
    call.chunk(&format!("{}<turn vo", &OPEN[10..])).await;
    call.chunk("ice=\"tinfer/quiet\">Hel").await;
    call.chunk("lo &am").await;
    call.chunk("p; welcome.").await;
    let flush = call.send(Input::Flush(Empty {})).await;
    call.chunk(" How are you?</turn></speak>").await;
    call.send(Input::Finish(Empty {})).await;

    let events = call.events().await.unwrap();
    let flushed = events.iter().position(|event| *event == Event::Flushed(flush)).unwrap();
    assert!(events[..flushed].iter().any(|event| matches!(event, Event::Audio(_))));
    assert!(events[flushed..].iter().any(|event| matches!(event, Event::Audio(_))));
    assert!(matches!(events.last(), Some(Event::End(end)) if !end.cancelled));
    server.stop().await;
}

#[tokio::test]
async fn cancel_ends_the_utterance_as_cancelled() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, pb::Config { manual_flush: true, ..config() }).await.unwrap();
    call.chunk(&format!("{OPEN}never rendered")).await;
    call.send(Input::Cancel(Empty {})).await;

    let events = call.events().await.unwrap();
    assert!(matches!(events.first(), Some(Event::Ready(_))));
    assert!(matches!(events.last(), Some(Event::End(end)) if end.cancelled));
    assert!(!events.iter().any(|event| matches!(event, Event::Audio(_))));
    server.stop().await;
}

#[tokio::test]
async fn half_close_finishes_like_finish() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(&format!("{OPEN}Hello.</speak>")).await;
    let Incremental { input, mut output, .. } = call;
    drop(input);

    let mut events = Vec::new();
    while let Some(event) = output.message().await.unwrap() {
        events.push(event.event.unwrap());
    }
    assert!(events.iter().any(|event| matches!(event, Event::Audio(_))));
    assert!(matches!(events.last(), Some(Event::End(end)) if !end.cancelled));
    server.stop().await;
}

#[tokio::test]
async fn cancel_during_generation_is_the_only_terminal_event() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(&format!("{OPEN}{}", "Some words to render. ".repeat(50))).await;
    call.send(Input::Flush(Empty {})).await;
    loop {
        if let Event::Audio(_) = call.output.message().await.unwrap().unwrap().event.unwrap() {
            break;
        }
    }
    call.send(Input::Cancel(Empty {})).await;

    let events = call.events().await.unwrap();
    let ends = events.iter().filter(|event| matches!(event, Event::End(_))).count();
    assert_eq!(ends, 1);
    assert!(matches!(events.last(), Some(Event::End(end)) if end.cancelled));
    server.stop().await;
}

#[tokio::test]
async fn malformed_markup_after_audio_fails_without_end() {
    let mut server = Server::start().await;
    let mut call = Incremental::open(&mut server, config()).await.unwrap();
    call.chunk(&format!("{OPEN}Hello there.")).await;
    let flush = call.send(Input::Flush(Empty {})).await;
    let mut audio = false;
    loop {
        match call.output.message().await.unwrap().unwrap().event.unwrap() {
            Event::Audio(_) => audio = true,
            Event::Flushed(sequence) if sequence == flush => break,
            _ => {}
        }
    }
    call.chunk("<blink>").await;

    let mut ended = false;
    let status = loop {
        match call.output.message().await {
            Ok(Some(event)) => ended |= matches!(event.event, Some(Event::End(_))),
            Ok(None) => panic!("the call must fail"),
            Err(status) => break status,
        }
    };
    assert!(audio && !ended);
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    server.stop().await;
}
