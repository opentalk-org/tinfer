use std::f64::consts::TAU;
use std::time::Duration;

use serde::{Deserialize, Serialize};

const SCRIPT: [&str; 10] = [
    "Dzień dobry, tu wirtualna asystentka biura obsługi. W czym mogę pomóc?",
    "Czy mogę prosić o pani imię i nazwisko?",
    "Dziękuję za informację.",
    "Proszę chwilę poczekać, sprawdzę to dla pana.",
    "Czy odpowiada pani wtorek rano, czy lepiej umówić wizytę w czwartek po południu?",
    "Mogę też przesłać państwu potwierdzenie na podany adres poczty elektronicznej.",
    "Tak, oczywiście. Proszę powiedzieć, w jakim mieście szukamy wolnego terminu.",
    "Nie ma żadnego problemu, przełożę wizytę na jutro.",
    "W takim razie wszystko jest już gotowe, życzę miłego dnia.",
    "Czy mogę jeszcze w czymś pomóc?",
];

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Viewer pacing, including the stagger before the first turn.
    Calls,
    /// Spread greetings over roughly one script cycle to separate sustained load from a startup burst.
    Steady,
    /// Keep a fixed number of requests in flight to measure generation capacity.
    Busy,
    /// A fixed amount of work for single-request latency and paired comparisons.
    Rounds,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct Plan(pub Mode, pub usize, pub usize);

impl Plan {
    pub fn warmup(self) -> Duration {
        match self.0 {
            Mode::Calls => Duration::from_secs(6),
            Mode::Steady => Duration::from_secs(30),
            Mode::Busy => Duration::from_secs(3),
            Mode::Rounds => Duration::ZERO,
        }
    }
}

/// A separate SplitMix64 sequence per caller makes the script independent of scheduling.
pub struct Caller {
    random: u64,
    pub step: usize,
}

impl Caller {
    pub fn new(seed: u64, index: usize) -> Self {
        Self { random: seed ^ ((index as u64) << 32), step: 0 }
    }

    fn next(&mut self) -> u64 {
        self.random = self.random.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.random;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    pub fn fraction(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// The caller speaks for half of a conversation on average. Match viewer/electron/calls.ts.
    pub fn gap(&mut self, audio: Duration) -> Duration {
        let normal = (-2.0 * (1.0 - self.fraction()).ln()).sqrt() * (TAU * self.fraction()).cos();
        let reply = (0.8 * normal - 0.32).exp();
        audio.mul_f64(1.0 + reply)
    }

    pub fn prompt(&mut self) -> (usize, &'static str, u64) {
        let index = match self.step % 4 {
            n @ 0..=1 => n,
            _ => 2 + self.next() as usize % (SCRIPT.len() - 2),
        };
        self.step += 1;
        (index, SCRIPT[index], self.next())
    }
}
