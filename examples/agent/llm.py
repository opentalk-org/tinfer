"""The language model: what to say, and whether it is the agent's turn to say it."""

import asyncio
import math
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import AsyncIterator

from openai import AsyncOpenAI

PERSONA = (
    "You are a helpful voice assistant on a phone call. Answer in one or two short spoken sentences. "
    "Plain words only: no lists, no markup, no emoji."
)

# Finished turn or not, as a list the model continues: small models follow examples better than rules.
WHOLE = [
    ("I wanted to ask about", "no"),
    ("I wanted to ask about your prices", "yes"),
    ("My phone number is", "no"),
    ("My phone number is five five two one", "yes"),
    ("Yes", "yes"),
    ("Yes, and also", "no"),
    ("Okay, thanks", "yes"),
    ("So what I mean is, um", "no"),
    ("Actually, I would rather come on Friday instead", "yes"),
    ("Could you tell me how much", "no"),
    ("Could you tell me how much it costs", "yes"),
    ("It's on the corner of Main Street", "yes"),
    ("I live at forty", "no"),
    ("No, that is not right", "yes"),
    ("Hold on, I need to", "no"),
    ("That's all, bye", "yes"),
]
WHOLE_PROMPT = (
    "Each line is what a caller on a phone call has said so far. 'Whole' says whether it is a finished turn "
    "that can be answered now (yes), or stops mid-sentence and will go on (no).\n\n"
    + "".join(f"Caller: {said}\nWhole: {answer}\n\n" for said, answer in WHOLE)
)

# Who the words are for: the agent (turn), nobody (listening), or someone else in the room (aside).
KIND = [
    ("talking", "Mm-hm", "listening"),
    ("talking", "No, that is wrong", "turn"),
    ("talking", "Okay", "listening"),
    ("talking", "Kids, be quiet please", "aside"),
    ("talking", "Hold on", "turn"),
    ("talking", "Yeah, right", "listening"),
    ("talking", "Can I ask something", "turn"),
    ("talking", "Honey, where are my keys", "aside"),
    ("talking", "Uh-huh, I see", "listening"),
    ("talking", "Sorry, what was the", "turn"),
    ("silent", "Yes please", "turn"),
    ("silent", "Okay", "turn"),
    ("silent", "Not now, I'm on the phone", "aside"),
    ("silent", "I wanted to ask about", "turn"),
    ("silent", "Can you pass me the salt", "aside"),
    ("silent", "What time do you close", "turn"),
    ("silent", "Did you feed the cat this morning", "aside"),
    ("silent", "My number is five five two", "turn"),
]
KIND_PROMPT = (
    "A caller is on the phone with a support assistant. Each entry says whether the assistant was talking or "
    "silent, and what the microphone picked up. 'Kind' is turn when the words are meant for the assistant, "
    "listening when the caller only shows they follow, and aside when the words are for someone else in the "
    "room and have nothing to do with the call.\n\n"
    + "".join(f"Assistant: {state}\nHeard: {said}\nKind: {kind}\n\n" for state, said, kind in KIND)
)
TRANSCRIPT = "<|im_start|>system\nTranscript of a phone call between a caller and a support assistant.<|im_end|>\n"
ENDINGS = (".", "?", "!", "<|im_end|>")
# A turn counts as finished from this probability up.
FINISHED = 0.4


class Verdict(Enum):
    """What the caller's latest words mean for the turn."""

    REPLY = "reply"
    WAIT = "wait"
    BACKCHANNEL = "backchannel"
    ASIDE = "aside"


@dataclass
class Llm:
    client: AsyncOpenAI
    model: str

    @classmethod
    def connect(cls, url: str, model: str) -> "Llm":
        return cls(AsyncOpenAI(base_url=url, api_key="local"), model)

    async def next_token(self, prompt: str) -> Counter:
        """The most likely next tokens after `prompt`, with their probabilities."""
        answer = await self.client.completions.create(
            model=self.model, prompt=prompt, max_tokens=1, logprobs=20, temperature=0
        )
        top = answer.choices[0].logprobs.top_logprobs[0]
        # " yes" and "yes" are different tokens of the same answer.
        tokens = Counter()
        for token, logprob in top.items():
            tokens[token.strip()] += math.exp(logprob)
        return tokens

    async def judge(self, history: list[dict], said: str, talking: bool) -> Verdict:
        """`talking` says whether the assistant is speaking over the caller's words."""
        said = said.rstrip(" .,?!")
        turns = "".join(f"<|im_start|>{turn['role']}\n{turn['content']}<|im_end|>\n" for turn in history[-4:])
        state = "talking" if talking else "silent"
        kind, whole, ending = await asyncio.gather(
            self.next_token(f"{KIND_PROMPT}Assistant: {state}\nHeard: {said}\nKind:"),
            self.next_token(f"{WHOLE_PROMPT}Caller: {said}\nWhole:"),
            self.next_token(f"{TRANSCRIPT}{turns}<|im_start|>user\n{said}"),
        )
        kinds = {name: sum(p for token, p in kind.items() if token and name.startswith(token)) for name in ("turn", "listening", "aside")}
        best = max(kinds, key=kinds.__getitem__)
        if best == "listening":
            return Verdict.BACKCHANNEL
        if best == "aside":
            return Verdict.ASIDE
        ends = sum(p for token, p in ending.items() if token.startswith(ENDINGS))
        return Verdict.REPLY if max(whole["yes"] / (whole["yes"] + whole["no"]), ends) >= FINISHED else Verdict.WAIT

    async def reply(self, history: list[dict], said: str) -> AsyncIterator[str]:
        stream = await self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": PERSONA}, *history, {"role": "user", "content": said}],
            max_tokens=120,
            temperature=0.5,
            stream=True,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        async for part in stream:
            piece = part.choices[0].delta.content
            if piece:
                yield piece
