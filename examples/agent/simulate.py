"""A scripted caller: plays lines into the agent in real time and prints what the agent does."""

import argparse
import asyncio
import json
import time
import urllib.request
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
from websockets.asyncio.client import ClientConnection, connect

RATE = 16000
STEP = 512
REPLY_RATE = 24000


class When(Enum):
    """When a line is said."""

    # Once the agent has answered the line before and gone quiet.
    ANSWERED = "answered"
    # While the agent is talking.
    OVER = "over"
    # Right after the line before, without waiting for the agent.
    NEXT = "next"


@dataclass
class Line:
    voice: str
    text: str
    # Seconds to wait once `when` holds.
    after: float
    when: When


SCRIPTS = {
    "turns": [
        Line("caller", "Hi, I'm calling because my order from last week still has not arrived.", 0.5, When.ANSWERED),
        Line("caller", "Sure, the order number is four five one nine.", 0.6, When.ANSWERED),
        Line("caller", "Thank you, that is all I needed.", 0.6, When.ANSWERED),
    ],
    "backchannel": [
        Line("caller", "Can you explain how a refund works, step by step?", 0.5, When.ANSWERED),
        Line("caller", "Mm-hm.", 1.5, When.OVER),
        Line("caller", "Okay.", 1.8, When.OVER),
    ],
    "interrupt": [
        Line("caller", "Can you explain how a refund works, step by step?", 0.5, When.ANSWERED),
        Line("caller", "Wait, sorry, I actually wanted to ask about delivery times instead.", 1.5, When.OVER),
    ],
    "aside": [
        Line("caller", "Hi, I would like to change my delivery address.", 0.5, When.ANSWERED),
        Line("other", "Hey, did you take the dog out this morning?", 0.4, When.OVER),
        Line("caller", "The new address is twelve Baker Street.", 2.5, When.ANSWERED),
    ],
    "pause": [
        Line("caller", "I wanted to ask about, um,", 0.5, When.ANSWERED),
        Line("caller", "the opening hours on Sunday.", 0.7, When.NEXT),
    ],
}


def synthesize(speech: str, model: str, voice: str, text: str) -> np.ndarray:
    request = urllib.request.Request(
        f"http://{speech}/v1/text-to-speech/{voice}/stream?output_format=pcm_{RATE}",
        data=json.dumps({"text": text, "model_id": model}).encode(),
        headers={"content-type": "application/json"},
    )
    return np.frombuffer(urllib.request.urlopen(request, timeout=60).read(), "<i2")


@dataclass
class Caller:
    socket: ClientConnection
    began: float = field(default_factory=time.perf_counter)
    # Samples waiting to be spoken; silence is sent when it is empty.
    speaking: np.ndarray = field(default_factory=lambda: np.zeros(0, "<i2"))
    # Wall time the agent's current reply started playing, and how much of it has arrived.
    reply_at: float | None = None
    reply_seconds: float = 0.0
    replies: int = 0
    # Lines said so far that expect an answer.
    spoken: int = 0
    totals: list[int] = field(default_factory=list)

    def now(self) -> float:
        return round(time.perf_counter() - self.began, 2)

    async def microphone(self) -> None:
        sent = 0
        while True:
            frame, self.speaking = self.speaking[:STEP], self.speaking[STEP:]
            await self.socket.send(np.pad(frame, (0, STEP - len(frame))).tobytes())
            if self.reply_at is not None:
                played = min(time.perf_counter() - self.reply_at, self.reply_seconds)
                await self.socket.send(json.dumps({"played": played}))
            sent += STEP
            await asyncio.sleep(max(0.0, self.began + sent / RATE - time.perf_counter()))

    async def listen(self) -> None:
        async for message in self.socket:
            if isinstance(message, bytes):
                self.reply_seconds += len(message) / 2 / REPLY_RATE
                continue
            event = json.loads(message)
            if event["type"] == "start":
                self.reply_at, self.reply_seconds, self.replies = time.perf_counter(), 0.0, self.replies + 1
            if event["type"] in ("stop", "agent"):
                self.reply_at = None
            if event["type"] == "latency":
                self.totals.append(event["total_ms"])
            if event["type"] != "heard":
                print(self.now(), json.dumps(event), flush=True)

    async def say(self, line: Line, audio: np.ndarray) -> None:
        while line.when is When.OVER and self.reply_at is None:
            await asyncio.sleep(0.02)
        while line.when is When.ANSWERED and (self.replies < self.spoken or self.reply_at is not None):
            await asyncio.sleep(0.02)
        self.spoken += line.when is When.ANSWERED
        await asyncio.sleep(line.after)
        print(self.now(), f"{line.voice}: {line.text}", flush=True)
        self.speaking = audio
        while len(self.speaking) > 0:
            await asyncio.sleep(0.02)
        print(self.now(), "voice ended", flush=True)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, help="host:port of the agent")
    parser.add_argument("--speech", required=True, help="host:port of the tinfer server that speaks the caller's lines")
    parser.add_argument("--speech-model", required=True)
    parser.add_argument("--caller", required=True, help="voice of the caller")
    parser.add_argument("--other", required=True, help="voice of a second person in the room")
    parser.add_argument("--script", required=True, choices=sorted(SCRIPTS))
    args = parser.parse_args()
    voices = {"caller": args.caller, "other": args.other}
    lines = SCRIPTS[args.script]
    audio = [synthesize(args.speech, args.speech_model, voices[line.voice], line.text) for line in lines]
    async with connect(f"ws://{args.agent}/call", max_size=None) as socket:
        caller = Caller(socket)
        tasks = [asyncio.create_task(caller.microphone()), asyncio.create_task(caller.listen())]
        for line, samples in zip(lines, audio):
            await caller.say(line, samples)
        await asyncio.sleep(1.0)
        while caller.reply_at is not None:
            await asyncio.sleep(0.05)
        await asyncio.sleep(0.5)
        for task in tasks:
            task.cancel()
        print("total_ms", caller.totals, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
