"""Turn-taking for one call: when to answer, when to keep talking, when to stop."""

import asyncio
import json
import time
from dataclasses import dataclass, field

from websockets.asyncio.server import ServerConnection

from ears import Ears
from llm import Llm, Verdict
from reply import Reply, Voice

# Seconds without a voice before a reply to an unfinished thought is prepared.
QUIET = 0.06
# Seconds without a voice before a finished turn is answered.
SILENCE = 0.2
# The same for a turn of one or two words.
SHORT = 0.5
# Seconds without a voice before an unfinished thought is answered anyway.
PATIENCE = 1.0
# Seconds of voice over the agent's speech before its volume is lowered.
ONSET = 0.1
# Seconds without a voice or words before the lowered volume is restored.
SETTLE = 0.4
# Where a word's voice lies, in seconds before the audio time it was recognized at.
WORD = (0.6, 0.2)
# Words that make an utterance more than a short remark: an unfinished thought said over the agent
# becomes an interruption, and a finished turn is answered without extra waiting.
TAKES = 3
NO_TURN = (Verdict.BACKCHANNEL, Verdict.ASIDE)


def report(task: asyncio.Task) -> None:
    """A failed background task must not vanish silently."""
    if not task.cancelled() and task.exception() is not None:
        raise task.exception()


@dataclass
class Session:
    socket: ServerConnection
    llm: Llm
    voice: Voice
    ears: Ears | None = None
    history: list[dict] = field(default_factory=list)
    # Everything recognized in the call, and the caller's words not yet answered or dropped.
    text: str = ""
    said: str = ""
    # Audio time the recognizer has worked through.
    progress: float = 0.0
    # Wall time of the last frame with a voice, and of the last recognized word.
    voiced_wall: float = 0.0
    word_wall: float = 0.0
    reply: Reply | None = None
    playing: bool = False
    played: float = 0.0
    ducked: bool = False
    # The words the current verdict is about; the verdict is None while it is being made.
    judged: str | None = None
    verdict: Verdict | None = None
    judging: asyncio.Task | None = None
    # Wall time the answered turn's voice ended, until the first audio of the answer went out.
    mark: float | None = None

    def emit(self, kind: str, **fields: object) -> None:
        task = asyncio.create_task(self.socket.send(json.dumps({"type": kind, **fields})))
        task.add_done_callback(report)

    def audio(self, pcm: bytes) -> None:
        self.ears.feed(pcm)
        if self.ears.voiced_for > 0:
            self.voiced_wall = time.perf_counter()
        self.think()

    def heard(self, text: str, at: float) -> None:
        assert text.startswith(self.text), "the recognizer rewrote words it had already given"
        words, self.text = text[len(self.text) :], text
        self.word_wall = time.perf_counter()
        if self.ears.other(at - WORD[0], at - WORD[1]):
            self.emit("aside", text=words.strip(), by="voice")
            return
        self.said += words
        self.emit("heard", text=self.said.strip())
        self.think()

    def advanced(self, at: float) -> None:
        self.progress = at
        self.think()

    def progressed(self, played: float) -> None:
        self.played = played
        if self.playing and self.reply.complete and played >= self.reply.seconds - 0.05:
            self.close_reply(self.reply.text, cut=False)

    def think(self) -> None:
        # The recognizer puts a sentence's full stop in front of the next word.
        said = self.said.strip().lstrip(".,?! ")
        if self.playing:
            self.overlap(said)
        elif said:
            self.listen(said)

    def judge(self, said: str, talking: bool) -> None:
        if self.judging is not None:
            self.judging.cancel()
        self.judged, self.verdict = said, None
        self.judging = asyncio.create_task(self.decide(said, talking))
        self.judging.add_done_callback(report)

    async def decide(self, said: str, talking: bool) -> None:
        verdict = await self.llm.judge(self.history, said, talking)
        self.verdict = verdict
        self.emit("verdict", value=verdict.value, text=said, talking=talking)
        self.think()

    def forget(self) -> None:
        """Drop the caller's words and whatever was being prepared for them."""
        self.said, self.judged, self.verdict = "", None, None
        if self.reply is not None and not self.playing:
            self.reply.cancel()
            self.reply = None

    def listen(self, said: str) -> None:
        """The agent is silent: answer once the caller is done."""
        if self.judged != said:
            self.forget_reply()
            self.judge(said, False)
        if self.verdict is None:
            return
        caught_up = self.progress - self.ears.hearing.recognizer.latency >= self.ears.voiced_at
        if self.verdict in NO_TURN:
            # Dropped only once the voice has stopped: more words may turn it into a real turn.
            if caught_up and self.ears.silent_for >= SILENCE:
                self.emit("ignored", text=said, why=self.verdict.value)
                self.forget()
            return
        # A finished turn is prepared while the voice still fades; an unfinished one once it is quiet.
        if self.reply is None and (self.verdict is Verdict.REPLY or self.ears.silent_for >= QUIET):
            self.reply = Reply(said, self.play)
            self.reply.start(self.llm, self.voice, list(self.history))
            self.reply.task.add_done_callback(report)
        patience = PATIENCE
        if self.verdict is Verdict.REPLY:
            # A word or two is often only the opening of a longer sentence.
            patience = SILENCE if len(said.split()) >= TAKES else SHORT
        if caught_up and self.ears.silent_for >= patience:
            self.answer(said)

    def forget_reply(self) -> None:
        if self.reply is not None:
            self.reply.cancel()
            self.reply = None

    def answer(self, said: str) -> None:
        self.history.append({"role": "user", "content": said})
        self.emit("user", text=said)
        self.said, self.judged, self.verdict = "", None, None
        self.playing, self.played, self.mark = True, 0.0, self.voiced_wall
        self.emit("start")
        asyncio.create_task(self.reply.release()).add_done_callback(report)

    async def play(self, audio: bytes) -> None:
        if self.mark is not None:
            reply, now = self.reply, time.perf_counter()
            self.emit(
                "latency",
                total_ms=round((now - self.mark) * 1000),
                heard_ms=round((self.word_wall - self.mark) * 1000),
                llm_ms=round((reply.first_token - reply.started) * 1000),
                speech_ms=round((reply.first_audio - reply.first_token) * 1000),
                ready_ms=round((reply.first_audio - self.mark) * 1000),
            )
            self.mark = None
        await self.socket.send(audio)

    def overlap(self, said: str) -> None:
        """The agent is talking: tell a listener's noise from someone taking the turn."""
        if self.ears.voiced_for >= ONSET and not self.ducked:
            self.duck(True)
        if said and self.judged != said:
            self.judge(said, True)
        # An unfinished thought takes the turn only once it is more than a listener's noise.
        takes = self.verdict is Verdict.REPLY or (self.verdict is Verdict.WAIT and len(said.split()) >= TAKES)
        if said and takes:
            self.emit("stop")
            self.reply.cancel()
            self.close_reply(self.reply.spoken(self.played), cut=True)
            self.judged, self.verdict = None, None
        elif said and self.verdict is not None and self.ears.silent_for >= SETTLE:
            self.emit("ignored", text=said, why=self.verdict.value)
            self.forget()
        elif self.ducked and not said and self.ears.silent_for >= SETTLE:
            self.duck(False)

    def duck(self, on: bool) -> None:
        self.ducked = on
        self.emit("duck", on=on)

    def close_reply(self, text: str, cut: bool) -> None:
        if text:
            self.history.append({"role": "assistant", "content": text})
        self.emit("agent", text=text, cut=cut)
        self.playing, self.reply = False, None
        if self.ducked:
            self.duck(False)

    def close(self) -> None:
        self.forget_reply()
        self.ears.close()
