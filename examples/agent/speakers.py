"""Streaming diarization: which voice is talking, frame by frame."""

import queue
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

RATE = 16000
# Seconds one output frame covers.
FRAME = 0.01


@dataclass
class Diarizer:
    """The model and its feature extractor, shared by every call."""

    model: AutoModelForAudioFrameClassification
    processor: AutoProcessor

    @classmethod
    def load(cls, path: str, mode: str) -> "Diarizer":
        processor = AutoProcessor.from_pretrained(path)
        processor.set_streaming_mode(mode)
        assert processor.feature_extractor.sampling_rate == RATE, "diarizer expects 16 kHz audio"
        model = AutoModelForAudioFrameClassification.from_pretrained(path, device_map="cuda")
        return cls(model, processor)


@dataclass
class Speakers:
    """One caller's diarization run. `run` blocks for the whole call, so it gets a thread."""

    diarizer: Diarizer
    on_frames: Callable[[np.ndarray], None]
    samples: queue.Queue = field(default_factory=queue.Queue)
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))

    def push(self, samples: np.ndarray) -> None:
        self.samples.put(samples)

    def close(self) -> None:
        self.samples.put(None)

    def take(self, start: int, end: int) -> np.ndarray | None:
        """Wait until the call has `end` samples, then return `start..end`; None once the call ended."""
        while len(self.audio) < end:
            more = self.samples.get()
            if more is None:
                return None
            self.audio = np.concatenate([self.audio, more])
        return self.audio[start:end]

    @torch.inference_mode()
    def run(self) -> None:
        processor, model = self.diarizer.processor, self.diarizer.model
        cache, frame, start, size = None, 0, 0, processor.num_samples_first_audio_chunk
        while True:
            chunk = self.take(start, start + size)
            if chunk is None:
                return
            inputs = processor(chunk, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=frame == 0)
            outputs = model(**inputs.to(model.device, dtype=model.dtype), speaker_cache=cache)
            cache = outputs.speaker_cache
            self.on_frames(outputs.logits[0].sigmoid().float().cpu().numpy())
            frame += processor.num_mel_frames_per_step
            start, size = processor.audio_chunk_start(frame), processor.num_samples_per_audio_chunk
