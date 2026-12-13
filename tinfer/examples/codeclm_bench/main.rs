//! Exercise the real engine without a socket, encoder, or network in the measurement.

mod measure;
mod workload;

use std::collections::BTreeMap;
use std::fs;
use std::sync::{Barrier, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use measure::{Request, Sample, Window, ms, synthesize};
use serde::Serialize;
use tinfer::{Config, Engine};
use workload::{Caller, Mode, Plan};

struct Run<'a> {
    engine: &'a Engine,
    voice: &'a str,
    seed: u64,
    plan: Plan,
    window: Window,
}

fn converse(run: &Run, line: usize) -> Vec<Sample> {
    let mut caller = Caller::new(run.seed, line);
    let mut samples = Vec::new();
    let mut due = run.window.start - run.plan.warmup();
    if matches!(run.plan.0, Mode::Calls | Mode::Steady) {
        due += run.plan.warmup().mul_f64(caller.fraction());
    }
    loop {
        if let Some(end) = run.window.end {
            if due >= end || Instant::now() >= end {
                break;
            }
        } else if caller.step == run.plan.2 {
            break;
        }
        if let Some(wait) = due.checked_duration_since(Instant::now()) {
            thread::sleep(wait);
        }
        let (prompt, text, seed) = caller.prompt();
        let request = Request { line, step: caller.step, prompt, text, seed, voice: run.voice };
        let start = Instant::now();
        let sample = synthesize(run.engine, request, run.window, start);
        let gap = match (sample.error.is_some(), run.plan.0) {
            (true, _) => Duration::from_secs(1),
            (false, Mode::Calls | Mode::Steady) => caller.gap(Duration::from_secs_f64(sample.speech_ms / 1000.0)),
            _ => Duration::ZERO,
        };
        samples.push(sample);
        due = start + gap;
    }
    samples
}

#[derive(Serialize)]
struct Record<'a> {
    plan: Plan,
    voice: &'a str,
    seed: u64,
    elapsed_ms: f64,
    counters: BTreeMap<String, u64>,
    samples: Vec<Sample>,
}

/// Include the entire run, including ramp and drain, so a cut take never goes unreported.
fn counters() -> BTreeMap<String, u64> {
    let mut values = BTreeMap::new();
    for family in prometheus::gather() {
        let name = family.get_name();
        if matches!(name, "tinfer_suspect_takes_total" | "tinfer_cache_waits_total" | "tinfer_takes_total") {
            for entry in family.get_metric() {
                let mut key = name.to_owned();
                for label in entry.get_label() {
                    key.push('.');
                    key.push_str(label.get_value());
                }
                values.insert(key, entry.get_counter().get_value() as u64);
            }
        }
    }
    values
}

fn benchmark(engine: &Engine, voice: &str, seed: u64, plan: Plan) {
    let Plan(mode, lines, length) = plan;
    assert!(lines > 0 && length > 0);
    let barrier = Barrier::new(lines + 1);
    let start = OnceLock::new();
    let before = counters();
    let samples = thread::scope(|scope| {
        let handles = (0..lines)
            .map(|line| {
                let (barrier, start) = (&barrier, &start);
                scope.spawn(move || {
                    barrier.wait();
                    let window = *start.get().unwrap();
                    converse(&Run { engine, voice, seed, plan, window }, line)
                })
            })
            .collect::<Vec<_>>();
        let begin = Instant::now() + plan.warmup();
        let end = (mode != Mode::Rounds).then(|| begin + Duration::from_secs(length as u64));
        start.set(Window { start: begin, end }).expect("one start per benchmark");
        barrier.wait();
        handles.into_iter().flat_map(|handle| handle.join().unwrap()).collect()
    });
    let window = start.get().unwrap();
    let elapsed_ms = ms(window.end.unwrap_or_else(Instant::now) - window.start);
    let mut counters = counters();
    for (name, count) in before {
        *counters.get_mut(&name).unwrap() -= count;
    }
    let record = Record { plan, voice, seed, elapsed_ms, counters, samples };
    println!("{}", serde_json::to_string(&record).unwrap());
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [path, voice, seed, plans] = args.as_slice() else {
        return Err("usage: codeclm_bench CONFIG VOICE SEED PLANS_JSON".into());
    };
    let mut config: Config = serde_yaml::from_str(&fs::read_to_string(path)?)?;
    // The script repeats its lines, and audio taken from the cache would be counted as generated.
    config.cache.enabled = false;
    let plans: Vec<Plan> = serde_json::from_str(plans)?;
    let seed = seed.parse()?;
    let setup = Instant::now();
    let engine = Engine::new(config)?;
    let mut params = engine.stream_params();
    params.model = serde_json::json!({"seed": seed});
    let warmup = engine.start_stream("codeclm", voice, "W czym mogę pomóc?", params)?;
    assert!(!warmup.collect_audio()?.is_empty());
    warmup.close()?;
    eprintln!("Ready after {:.3}s", setup.elapsed().as_secs_f64());
    for plan in plans {
        eprintln!("Running {plan:?}");
        benchmark(&engine, voice, seed, plan);
    }
    engine.stop()?;
    Ok(())
}
