# Voice agent

A full-duplex voice agent built around the tinfer speech server: streaming speech recognition, a small
LLM, and tinfer speaking the reply while the LLM is still writing it.

| Part | What runs |
|---|---|
| Speech recognition | `nvidia/nemotron-speech-streaming-en-0.6b` (English), fed 32 ms microphone frames |
| Who is speaking | `nvidia/Nemotron-3-Diarization` at its 0.32 s setting |
| Voice activity | Silero VAD |
| LLM | any OpenAI-compatible server with a completions endpoint that returns token probabilities (vLLM) |
| Speech | tinfer, over `stream-input` |

## How a turn is taken

- Every recognized word is judged by the LLM with three one-token requests: is it meant for the agent, is
  the caller only showing they listen, and is the sentence finished.
- A reply is written and spoken ahead of time as soon as a turn looks finished, and held back. It is played
  once the caller has been quiet for 0.2 s and the recognizer has caught up; it is thrown away if they go on.
- An unfinished thought is answered after 1 s of quiet.
- While the agent talks, a voice lowers its volume. Listening sounds ("mm-hm", "okay") and words for someone
  else are dropped; anything else stops the reply, and the call history keeps only the part that was heard.
- Words in a voice other than the caller's are dropped as soon as the diarizer tells the voices apart.

## Run

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python "git+https://github.com/huggingface/transformers" accelerate websockets numpy silero-vad openai

.venv/bin/python server.py --host 0.0.0.0 --port 8443 \
  --recognizer models/asr-en --diarizer models/diar --lookahead 1 \
  --llm http://127.0.0.1:8100/v1 --llm-model qwen3-4b \
  --speech 127.0.0.1:8000 --speech-model codeclm --voice magda \
  --cert tls.crt --key tls.key
```

Browsers give the microphone only to `https` pages (or `localhost`), hence the certificate. Echo
cancellation is the browser's: use headphones if the agent hears itself.

## Scripted calls

`simulate.py` plays lines into the agent in real time, with tinfer speaking the caller, and prints the
agent's decisions and the time from the caller's voice ending to the first reply audio.

```bash
.venv/bin/python simulate.py --agent 127.0.0.1:8767 --speech 127.0.0.1:8000 --speech-model codeclm \
  --caller lector100 --other 100 --script interrupt
```

Scripts: `turns`, `backchannel`, `interrupt`, `aside`, `pause`. The scripted caller needs the agent
without `--cert`.
