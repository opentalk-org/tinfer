"""Streaming speech recognition: microphone samples in, text out as it is recognized."""

import queue
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np
import torch
from transformers import AutoModelForRNNT, AutoProcessor
from transformers.generation.streamers import BaseStreamer

RATE = 16000


@dataclass
class Recognizer:
    """The model and its feature extractor, shared by every call."""

    model: AutoModelForRNNT
    processor: AutoProcessor

    @classmethod
    def load(cls, path: str, lookahead: int) -> "Recognizer":
        processor = AutoProcessor.from_pretrained(path)
        processor.set_num_lookahead_tokens(lookahead)
        assert processor.feature_extractor.sampling_rate == RATE, "recognizer expects 16 kHz audio"
        model = AutoModelForRNNT.from_pretrained(path, device_map="cuda", dtype=torch.float32)
        return cls(model, processor)

    @property
    def latency(self) -> float:
        """Seconds of audio the model needs after a word before it can emit it."""
        return self.processor.streaming_latency_ms / 1000


@dataclass
class Hearing(BaseStreamer):
    """One caller's recognition run. `run` blocks for the whole call, so it gets a thread."""

    recognizer: Recognizer
    on_text: Callable[[str, float], None]
    on_progress: Callable[[float], None]
    samples: queue.Queue = field(default_factory=queue.Queue)
    audio: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    ids: list[int] = field(default_factory=list)
    text: str = ""
    heard: float = 0.0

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
        # The second chunk of the shortest latency setting reaches back before the call began.
        return np.concatenate([np.zeros(max(-start, 0), np.float32), self.audio[max(start, 0) : end]])

    def features(self, first: torch.Tensor) -> Iterator[torch.Tensor]:
        processor, model = self.recognizer.processor, self.recognizer.model
        extractor = processor.feature_extractor
        yield first[:, : processor.num_mel_frames_first_audio_chunk, :]
        frame = processor.num_mel_frames_first_audio_chunk
        while True:
            start = frame * extractor.hop_length - extractor.n_fft // 2
            end = start + processor.num_samples_per_audio_chunk
            self.on_progress(self.heard)
            chunk = self.take(start, end)
            if chunk is None:
                return
            self.heard = end / RATE
            inputs = processor(chunk, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=False, return_tensors="pt")
            yield inputs.to(model.device, dtype=model.dtype).input_features
            frame += processor.num_mel_frames_per_audio_chunk

    def run(self) -> None:
        processor, model = self.recognizer.processor, self.recognizer.model
        head = self.take(0, processor.num_samples_first_audio_chunk)
        if head is None:
            return
        self.heard = len(head) / RATE
        first = processor(head, sampling_rate=RATE, is_streaming=True, is_first_audio_chunk=True, return_tensors="pt")
        first = first.to(model.device, dtype=model.dtype)
        model.generate(**{**first, "input_features": self.features(first.input_features), "streamer": self})

    def put(self, value: torch.Tensor) -> None:
        self.ids.extend(value.flatten().tolist())
        text = self.recognizer.processor.tokenizer.decode(self.ids, skip_special_tokens=True)
        if text != self.text:
            self.text = text
            self.on_text(text, self.heard)

    def end(self) -> None:
        pass
