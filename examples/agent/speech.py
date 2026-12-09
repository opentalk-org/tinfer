"""Text to speech over the server's streaming-input websocket: words in as they come, audio out."""

import base64
import json
from dataclasses import dataclass
from typing import AsyncIterator

from websockets.asyncio.client import ClientConnection, connect

# Sample rate of the audio asked for.
RATE = 24000


@dataclass
class Speech:
    socket: ClientConnection
    # Text not sent yet: the server takes whole words only, so the last one waits for its end.
    held: str = ""

    @classmethod
    async def open(cls, host: str, model: str, voice: str) -> "Speech":
        url = f"ws://{host}/v1/text-to-speech/{voice}/stream-input?model_id={model}&output_format=pcm_{RATE}&inactivity_timeout=60"
        socket = await connect(url, max_size=None)
        await socket.send(json.dumps({"text": " "}))
        return cls(socket)

    async def say(self, piece: str) -> None:
        self.held += piece
        cut = max(self.held.rfind(" "), self.held.rfind("\n")) + 1
        if self.held[:cut].strip():
            await self.socket.send(json.dumps({"text": self.held[:cut]}))
            self.held = self.held[cut:]

    async def finish(self) -> None:
        if self.held.strip():
            await self.socket.send(json.dumps({"text": self.held + " "}))
        self.held = ""
        await self.socket.send(json.dumps({"text": ""}))

    async def audio(self) -> AsyncIterator[bytes]:
        async for message in self.socket:
            reply = json.loads(message)
            assert "error" not in reply, f"speech server refused the stream: {reply}"
            if reply["audio"]:
                yield base64.b64decode(reply["audio"])

    async def close(self) -> None:
        await self.socket.close()
