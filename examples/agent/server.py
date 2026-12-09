"""Voice agent: serves the call page and runs one call per websocket."""

import argparse
import asyncio
import json
import ssl
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from websockets.asyncio.server import ServerConnection, serve
from websockets.datastructures import Headers
from websockets.http11 import Request, Response

from ears import Ears, Models
from llm import Llm
from reply import Voice
from session import Session

HERE = Path(__file__).parent
PAGES = {"/": ("index.html", "text/html"), "/audio.js": ("audio.js", "text/javascript")}


@dataclass
class Agent:
    models: Models
    llm: Llm
    voice: Voice

    def page(self, connection: ServerConnection, request: Request) -> Response | None:
        if request.path == "/call":
            return None
        if request.path not in PAGES:
            return connection.respond(HTTPStatus.NOT_FOUND, "not found\n")
        name, kind = PAGES[request.path]
        return Response(200, "OK", Headers({"Content-Type": f"{kind}; charset=utf-8"}), (HERE / name).read_bytes())

    async def call(self, socket: ServerConnection) -> None:
        session = Session(socket, self.llm, self.voice)
        session.ears = Ears.start(self.models, asyncio.get_running_loop(), session.heard, session.advanced)
        try:
            async for message in socket:
                if isinstance(message, bytes):
                    session.audio(message)
                else:
                    session.progressed(json.loads(message)["played"])
        finally:
            session.close()


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--recognizer", required=True, help="folder of the streaming speech recognition model")
    parser.add_argument("--diarizer", required=True, help="folder of the streaming diarization model")
    parser.add_argument("--lookahead", type=int, required=True, help="recognizer look-ahead in 80 ms steps: 0, 1, 6 or 13")
    parser.add_argument("--llm", required=True, help="OpenAI-compatible base URL")
    parser.add_argument("--llm-model", required=True)
    parser.add_argument("--speech", required=True, help="host:port of the tinfer server")
    parser.add_argument("--speech-model", required=True)
    parser.add_argument("--voice", required=True)
    parser.add_argument("--cert", help="TLS certificate; browsers give the microphone only to https pages")
    parser.add_argument("--key")
    args = parser.parse_args()
    secure = None
    if args.cert:
        secure = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        secure.load_cert_chain(args.cert, args.key)
    agent = Agent(
        Models.load(args.recognizer, args.diarizer, args.lookahead),
        Llm.connect(args.llm, args.llm_model),
        Voice(args.speech, args.speech_model, args.voice),
    )
    async with serve(agent.call, args.host, args.port, process_request=agent.page, ssl=secure, max_size=None):
        print("ready", flush=True)
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
