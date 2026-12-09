"""One spoken reply, prepared ahead of the moment it may be heard."""

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from llm import Llm
from speech import RATE, Speech


@dataclass
class Voice:
    """Where and how replies are spoken."""

    host: str
    model: str
    name: str


@dataclass
class Reply:
    """Generated as soon as the caller might be done, so it can still be thrown away unheard."""

    said: str
    send: Callable[[bytes], Awaitable[None]]
    started: float = field(default_factory=time.perf_counter)
    text: str = ""
    # Audio made before the reply was released to the caller.
    held: list[bytes] = field(default_factory=list)
    released: bool = False
    first_token: float | None = None
    first_audio: float | None = None
    first_sent: float | None = None
    seconds: float = 0.0
    complete: bool = False
    task: asyncio.Task | None = None

    def start(self, llm: Llm, voice: Voice, history: list[dict]) -> None:
        self.task = asyncio.create_task(self.run(llm, voice, history))

    async def run(self, llm: Llm, voice: Voice, history: list[dict]) -> None:
        speech = await Speech.open(voice.host, voice.model, voice.name)
        try:
            listen = asyncio.create_task(self.collect(speech))
            async for piece in llm.reply(history, self.said):
                self.first_token = self.first_token or time.perf_counter()
                self.text += piece
                await speech.say(piece)
            await speech.finish()
            await listen
            self.complete = True
        finally:
            listen.cancel()
            await speech.close()

    async def collect(self, speech: Speech) -> None:
        async for audio in speech.audio():
            self.first_audio = self.first_audio or time.perf_counter()
            self.seconds += len(audio) / 2 / RATE
            if self.released:
                await self.deliver(audio)
            else:
                self.held.append(audio)

    async def deliver(self, audio: bytes) -> None:
        self.first_sent = self.first_sent or time.perf_counter()
        await self.send(audio)

    async def release(self) -> None:
        """The caller is done: let them hear what is ready and everything after it."""
        self.released = True
        held, self.held = self.held, []
        for audio in held:
            await self.deliver(audio)

    def cancel(self) -> None:
        self.task.cancel()

    def spoken(self, played: float) -> str:
        """The part of the text the caller heard, taking the words as evenly spread over the audio."""
        words = self.text.split()
        return " ".join(words[: round(len(words) * min(played / self.seconds, 1.0))])
