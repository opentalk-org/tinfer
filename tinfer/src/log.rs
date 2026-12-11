//! The server's log on stderr and the trace each line belongs to. A line is one JSON object
//! with the keys the other services of a deployment log with (`timestamp`, `level`,
//! `message`, `target`) and the fields of the event and of its stream beside them:
//! `trace_id` and `span_id` at the top are what an OpenTelemetry collector that reads
//! container logs takes a record's trace from.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::fmt;
use std::hash::{BuildHasher, Hasher};
use std::sync::Mutex;

use tracing::field::{Field, Visit};
use tracing::{Event, Span, Subscriber};
use tracing_appender::non_blocking::WorkerGuard;
use tracing_subscriber::fmt::format::{FormatEvent, FormatFields, JsonFields, Writer};
use tracing_subscriber::fmt::time::{FormatTime, SystemTime};
use tracing_subscriber::fmt::{FmtContext, FormattedFields};
use tracing_subscriber::registry::LookupSpan;

static STREAMS: Mutex<Option<HashMap<u64, Span>>> = Mutex::new(None);

/// The trace a stream's work belongs to, in the W3C Trace Context form: the caller's trace
/// when it named one, so that its records and the server's join.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Trace {
    /// 32 lowercase hex digits.
    pub trace_id: String,
    /// The server's span for the stream, 16 lowercase hex digits.
    pub span_id: String,
    /// The caller's span, when it named one.
    pub parent_span_id: Option<String>,
    /// The call the caller serves, when it named one.
    pub call_id: Option<String>,
}

fn random() -> u64 {
    RandomState::new().build_hasher().finish()
}

fn hex(text: &str, digits: usize) -> Option<String> {
    let text = text.to_ascii_lowercase();
    (text.len() == digits && text.bytes().all(|byte| byte.is_ascii_hexdigit()) && text.bytes().any(|byte| byte != b'0')).then_some(text)
}

impl Trace {
    /// A trace of its own, for a stream whose caller named none.
    pub fn fresh() -> Self {
        Self { trace_id: format!("{:016x}{:016x}", random(), random() | 1), span_id: format!("{:016x}", random() | 1), parent_span_id: None, call_id: None }
    }

    /// The trace of a `traceparent` header: `version-trace-span-flags`.
    pub fn from_traceparent(header: &str) -> Option<Self> {
        let mut parts = header.trim().split('-');
        let (_version, trace, span) = (parts.next()?, parts.next()?, parts.next()?);
        Some(Self { trace_id: hex(trace, 32)?, parent_span_id: Some(hex(span, 16)?), ..Self::fresh() })
    }

    /// The trace of an `x-b3-traceid` header: 32 hex digits, 16 that are padded on the left,
    /// or a UUID, whose digits are a trace id once its dashes are gone.
    pub fn from_b3(trace: &str, span: Option<&str>) -> Option<Self> {
        let digits = trace.trim().replace('-', "");
        let trace_id = hex(&digits, 32).or_else(|| hex(&digits, 16).map(|low| format!("{:0>32}", low)))?;
        Some(Self { trace_id, parent_span_id: span.and_then(|span| hex(span.trim(), 16)), ..Self::fresh() })
    }
}

/// Notes the span of an open stream, for the lines of a model, which knows a stream only by
/// its number.
pub(crate) fn enter(stream: u64, span: Span) {
    STREAMS.lock().expect("log streams lock poisoned").get_or_insert_default().insert(stream, span);
}

pub(crate) fn leave(stream: u64) {
    STREAMS.lock().expect("log streams lock poisoned").get_or_insert_default().remove(&stream);
}

/// The span of an open stream; a stream that closed meanwhile has none, and its line stands alone.
pub(crate) fn of(stream: u64) -> Span {
    STREAMS.lock().expect("log streams lock poisoned").get_or_insert_default().get(&stream).cloned().unwrap_or_else(Span::none)
}

/// Collects an event's fields as JSON values.
struct Fields<'a>(&'a mut serde_json::Map<String, serde_json::Value>);

impl Visit for Fields<'_> {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.0.insert(field.name().into(), value.into());
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.0.insert(field.name().into(), value.into());
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.0.insert(field.name().into(), value.into());
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.0.insert(field.name().into(), value.into());
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.0.insert(field.name().into(), value.into());
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.0.insert(field.name().into(), format!("{value:?}").into());
    }
}

/// Writes an event as one flat JSON object: the stock JSON form nests an event's fields and
/// its spans' under keys of their own, where a collector does not look for a trace.
struct Flat;

impl<S, N> FormatEvent<S, N> for Flat
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(&self, context: &FmtContext<'_, S, N>, mut writer: Writer<'_>, event: &Event<'_>) -> fmt::Result {
        let mut record = serde_json::Map::new();
        let mut timestamp = String::new();
        SystemTime.format_time(&mut Writer::new(&mut timestamp))?;
        record.insert("timestamp".into(), timestamp.into());
        record.insert("level".into(), event.metadata().level().as_str().into());
        record.insert("target".into(), event.metadata().target().into());
        for span in context.event_scope().into_iter().flat_map(|scope| scope.from_root()) {
            let extensions = span.extensions();
            let fields = extensions.get::<FormattedFields<N>>().expect("a span's fields are formatted when it is made");
            let serde_json::Value::Object(fields) = serde_json::from_str(fields).map_err(|_| fmt::Error)? else { return Err(fmt::Error) };
            record.extend(fields);
        }
        event.record(&mut Fields(&mut record));
        writeln!(writer, "{}", serde_json::Value::Object(record))
    }
}

/// Starts the log of the process: JSON lines, or lines for a reader with `PRETTY=1`, as the
/// services beside this one do. Lines are written by a thread of their own, so a full pipe
/// holds no audio up; the guard writes what is left when it is dropped.
pub fn init() -> WorkerGuard {
    let (writer, guard) = tracing_appender::non_blocking(std::io::stderr());
    let builder = tracing_subscriber::fmt().with_writer(writer);
    if std::env::var("PRETTY").is_ok_and(|value| value == "1") {
        builder.with_ansi(false).init();
    } else {
        builder.fmt_fields(JsonFields::new()).event_format(Flat).init();
    }
    // A panic is a line of the log as any other, with the level a collector alerts on.
    std::panic::set_hook(Box::new(|panic| tracing::error!(error.message = %panic, "Panic")));
    guard
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_caller_trace_is_kept_and_a_bad_one_refused() {
        let trace = Trace::from_traceparent("00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01").unwrap();
        assert_eq!((trace.trace_id.as_str(), trace.parent_span_id.as_deref()), ("4bf92f3577b34da6a3ce929d0e0e4736", Some("00f067aa0ba902b7")));
        assert!(Trace::from_traceparent("00-00000000000000000000000000000000-00f067aa0ba902b7-01").is_none());
        assert!(Trace::from_traceparent("nonsense").is_none());
        let uuid = Trace::from_b3("5e8a3c1e-9f0b-4d2a-8c7e-1a2b3c4d5e6f", None).unwrap();
        assert_eq!(uuid.trace_id, "5e8a3c1e9f0b4d2a8c7e1a2b3c4d5e6f");
        assert_eq!(Trace::from_b3("463ac35c9f6413ad", None).unwrap().trace_id, "0000000000000000463ac35c9f6413ad");
        assert_ne!(Trace::fresh().trace_id, Trace::fresh().trace_id);
    }
}
