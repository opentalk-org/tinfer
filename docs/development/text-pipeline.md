# Text pipeline: from client text to model input

How committed text becomes something a model can render, for every model. The engine owns
the stages that are the same for all models, and a model supplies only what is specific to it:
its tokens, its limit and its capacity. Nothing in the engine names a model.

## Why this split

A model has two kinds of limits that client text does not respect:

- **Length.** A model renders a bounded number of its own tokens at once (StyleTTS2: 511
  phonemes, fixed by ALBERT's 512 positions). Text length says little about token count:
  numbers, URLs and abbreviations expand many times over when phonemized.
- **Resources.** Device memory, captured graph shapes and batch slots are finite.

Handling these inside each model would repeat the same splitting and waiting logic in every
model, each with its own cut rules. Handling them with errors fails requests that the engine
could have served. So each limit has exactly one owner:

| Concern | Owner | Model supplies |
| --- | --- | --- |
| When text is committed, in what size | Chunker (engine) | nothing |
| Text to model symbols, once | Model | `tokenize` |
| Cutting what does not fit | Segmenter (engine) | `max_tokens` |
| Starting only what fits in resources | Scheduler (engine) | `capacity` |
| Rendering | Model | `step` |

## Stages

```
client text -> Chunker -> Unit -> Tokenize -> Segmenter -> Scheduler -> Model step
               engine     text    model,      engine        engine       model, GPU
                                  CPU pool
```

### 1. Chunker: whole sentences

The chunker decides when text is committed and how much. It keeps sentences whole: a chunk
shorter than 120 characters takes the next sentence too, and only a sentence longer than 400
characters is cut, at a comma where one fits and at a space otherwise. While input is still
arriving it holds back the last sentence and a short last chunk. No model limit leaks into
it. Its tests pin its output, and nothing in this pipeline changes a chunk it produces.

### 2. Tokenize: the model converts a unit once

```rust
fn tokenize(&self, unit: &Unit) -> Result<Tokenized>;

pub struct Tokenized {
    /// One entry per model token.
    pub tokens: Vec<Token>,
    /// Model-private data the step needs, such as the token ids; opaque to the engine.
    pub payload: Box<dyn Any + Send>,
}

pub struct Token {
    /// The byte span of `Unit::text` this token renders; empty for inserted tokens.
    pub source: Range<usize>,
    /// How strong a break precedes this token.
    pub boundary: Boundary,
}

pub enum Boundary { None, Word, Clause, Sentence, Line, Paragraph }
```

- It is the only place text is converted. StyleTTS2's is its phonemize-with-alignment pass;
  the phonemes are never produced again, so expansion is measured exactly, once.
- Boundaries come from the same separator classes the chunker splits by, so a model's cut
  rules and the chunker's cut rules cannot drift apart: both use one classifier in `text/`.
- The engine runs it on a CPU worker pool as soon as a unit is committed, so it overlaps the
  GPU rendering earlier units rather than sitting in front of the next step.
- Zero tokens (punctuation only, unspeakable symbols) is a valid answer: the engine finishes
  that unit with no audio and never steps the model for it.

### 3. Segmenter: the engine cuts what does not fit

A model declares `max_tokens`. The segmenter, model-independent code in the engine, cuts a
`Tokenized` into segments of at most that many tokens:

- It prefers the strongest boundary within reach: paragraph, then line, sentence, clause and
  word; a single word longer than the limit (a long number, a URL) is cut between tokens, as
  the last resort.
- It slices the tokens and payload; it never tokenizes again.
- A unit that fits is one segment, untouched: today's path, at no cost.
- Each segment keeps its tokens' source spans, so alignment needs no remapping.

The model renders a unit's segments in order as one stream of audio. Continuity across a
segment boundary is the same mechanism a streaming model already needs between units.
Anything a model derives from a unit's length is its own concern and computed from the whole
unit, not per segment (StyleTTS2 slows speech slightly for longer texts).

### 4. Scheduler: start only what fits

```rust
fn capacity(&self) -> Capacity;
```

- The model reports how many more segments it can start now; StyleTTS2 counts free feature
  rows and batch slots. A model without such limits reports unlimited.
- The scheduler starts at most that many; the rest wait in their streams' queues while
  running segments continue and release resources. A request never fails for lack of model
  resources, and waiting cannot deadlock: running segments always finish and free capacity.
- Admission happens earlier, at the stream: a configured stream limit refuses a new stream
  when the engine is full, at connect time (HTTP 503, WebSocket close, gRPC
  `RESOURCE_EXHAUSTED`), never mid-stream.

### 5. Step: the model renders segments that fit

`step` receives segments that are within `max_tokens` and within capacity. It does not
validate length or handle running out; those cannot happen.

## GPU runtime support, in `gpu/`

Model-independent pieces any native model can use:

- **Row pool.** Device rows of a fixed width, allocated in pages on demand, freed by drop
  guards. Graphs address rows through a device page table, so they stay valid as the pool
  grows. A model declares the row width; StyleTTS2's is 512 text and 640 duration features.
- **Scatter and gather kernels**: write rows by index, read rows by index with -1 as zero.

## What each model implements

| Item | StyleTTS2 | Stub |
| --- | --- | --- |
| `tokenize` | espeak phonemes with alignment spans; IPA input bypasses espeak | one token per character |
| `max_tokens` | 511 | unlimited |
| `capacity` | free feature rows and batch slots | unlimited |
| `step` | encoder on new segments, decoder windows | renders characters |

## Order of work

1. `text/`: one boundary classifier shared by chunker and segmenter; chunker output pinned
   by tests before and after.
2. `Model` contract: `tokenize`, `max_tokens`, `capacity`; `Unit` carries `Tokenized`.
3. Engine: tokenize pool, segmenter, capacity-aware scheduling, zero-token units, stream
   limit with clean refusal on every frontend.
4. `gpu/`: row pool with page table; scatter and gather kernels.
5. StyleTTS2 and stub on the contract; their length checks and store errors removed.
6. Tests: expansion past the limit (long numbers, URLs), a word longer than the limit,
   punctuation-only units, capacity exhaustion under load, refusal at the stream limit.

## Open questions

- Alignment is computed by each model from its durations. With token spans in `Tokenized`,
  the engine could build alignment generically from per-token timings; worth doing once a
  second model needs alignment.
- Incremental models (`TextInput::Incremental`) receive committed text before a sentence
  ends. They tokenize the same way; whether the segmenter should hold back an incomplete
  segment's tail is decided with the first such model.
