"""Everything that listens to one caller: voice activity, words, and who is speaking."""

import asyncio
import threading
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from silero_vad import load_silero_vad

from hearing import RATE, Hearing, Recognizer
from speakers import FRAME, Diarizer, Speakers

# Samples in one microphone frame: the size the voice activity model takes.
STEP = 512
VOICED = 0.5
# A speaker counts as the caller once this many seconds of their voice were heard.
KNOWN = 1.0


@dataclass
class Models:
    """Loaded once, shared by every call."""

    recognizer: Recognizer
    diarizer: Diarizer

    @classmethod
    def load(cls, recognizer: str, diarizer: str, lookahead: int) -> "Models":
        return cls(Recognizer.load(recognizer, lookahead), Diarizer.load(diarizer, "ultra_low_latency"))


@dataclass
class Ears:
    hearing: Hearing
    speakers: Speakers
    activity: torch.nn.Module = field(default_factory=load_silero_vad)
    # Seconds of audio received.
    clock: float = 0.0
    # Audio time of the last frame with a voice in it.
    voiced_at: float = -1.0
    # Seconds the current run of voice has lasted; zero in silence.
    voiced_for: float = 0.0
    # Per 10 ms frame, how active each speaker is.
    frames: np.ndarray = field(default_factory=lambda: np.zeros((0, 8), np.float32))
    totals: np.ndarray = field(default_factory=lambda: np.zeros(8, np.float32))

    @classmethod
    def start(cls, models: Models, loop: asyncio.AbstractEventLoop, on_text: Callable, on_progress: Callable) -> "Ears":
        hearing = Hearing(
            models.recognizer,
            lambda text, heard: loop.call_soon_threadsafe(on_text, text, heard),
            lambda heard: loop.call_soon_threadsafe(on_progress, heard),
        )
        ears = cls(hearing, Speakers(models.diarizer, lambda frames: None))
        ears.speakers.on_frames = lambda frames: loop.call_soon_threadsafe(ears.note, frames)
        threading.Thread(target=hearing.run, daemon=True).start()
        threading.Thread(target=ears.speakers.run, daemon=True).start()
        return ears

    def note(self, frames: np.ndarray) -> None:
        self.frames = np.concatenate([self.frames, frames])
        self.totals += frames.sum(0) * FRAME

    def feed(self, pcm: bytes) -> None:
        samples = np.frombuffer(pcm, "<i2").astype(np.float32) / 32768
        assert len(samples) == STEP, "microphone frames must be 512 samples"
        self.hearing.push(samples)
        self.speakers.push(samples)
        self.clock += STEP / RATE
        if self.activity(torch.from_numpy(samples), RATE).item() >= VOICED:
            self.voiced_at = self.clock
            self.voiced_for += STEP / RATE
        else:
            self.voiced_for = 0.0

    @property
    def silent_for(self) -> float:
        return self.clock - self.voiced_at

    def other(self, start: float, end: float) -> bool:
        """Whether the voice heard in `start..end` belongs to someone other than the caller."""
        caller = int(self.totals.argmax())
        span = self.frames[int(max(start, 0) / FRAME) : int(end / FRAME)]
        if self.totals[caller] < KNOWN or len(span) == 0:
            return False
        level = span.mean(0)
        return int(level.argmax()) != caller and level.max() >= VOICED

    def close(self) -> None:
        self.hearing.close()
        self.speakers.close()
