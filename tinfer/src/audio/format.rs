use std::str::FromStr;

use super::{AudioError, Result};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AudioEncoding {
    Pcm16,
    WavPcm16,
    MuLaw,
    ALaw,
    Mp3,
    Opus,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AudioFormat {
    pub encoding: AudioEncoding,
    pub sample_rate: u32,
    pub bitrate_kbps: Option<u16>,
}

impl AudioFormat {
    /// The one rule for which encodings, rates and bit rates the server produces. Every
    /// frontend resolves its request through it, so they all offer the same formats.
    pub fn resolve(encoding: AudioEncoding, sample_rate: u32, bitrate_kbps: Option<u16>) -> Option<Self> {
        let produced = matches!(
            (encoding, sample_rate, bitrate_kbps),
            (AudioEncoding::Pcm16 | AudioEncoding::WavPcm16, 8_000 | 16_000 | 22_050 | 24_000 | 32_000 | 44_100 | 48_000, None)
                | (AudioEncoding::MuLaw | AudioEncoding::ALaw, 8_000, None)
                | (AudioEncoding::Mp3, 22_050, Some(32))
                | (AudioEncoding::Mp3, 24_000, Some(48))
                | (AudioEncoding::Mp3, 44_100, Some(32 | 64 | 96 | 128 | 192))
                | (AudioEncoding::Opus, 48_000, Some(32 | 64 | 96 | 128 | 192))
        );
        produced.then_some(Self { encoding, sample_rate, bitrate_kbps })
    }
}

impl FromStr for AudioFormat {
    type Err = AudioError;

    fn from_str(value: &str) -> Result<Self> {
        let unknown = || AudioError::UnknownFormat(value.into());
        let parts = value.split('_').collect::<Vec<_>>();
        let (name, rate, bitrate) = match parts.as_slice() {
            [name, rate] => (*name, rate, None),
            [name, rate, bitrate] => (*name, rate, Some(bitrate.parse().map_err(|_| unknown())?)),
            _ => return Err(unknown()),
        };
        let encoding = match name {
            "pcm" => AudioEncoding::Pcm16,
            "wav" => AudioEncoding::WavPcm16,
            "ulaw" => AudioEncoding::MuLaw,
            "alaw" => AudioEncoding::ALaw,
            "mp3" => AudioEncoding::Mp3,
            "opus" => AudioEncoding::Opus,
            _ => return Err(unknown()),
        };
        Self::resolve(encoding, rate.parse().map_err(|_| unknown())?, bitrate).ok_or_else(unknown)
    }
}
