# Features: who renders what

Every speech feature is decided in one place, `src/markup/features.rs`. Frontends translate
their protocol into the engine's input vocabulary (`src/markup`) and never decide support.

## Rule 1: a feature's kind says where it acts

| Kind | Changes | Acts |
| --- | --- | --- |
| Text | what is said | on the text, before the model |
| Control | how a stretch is said | on units the model renders |
| Event | a point on the timeline | between or inside units |
| Audio | the output signal | on audio, after the model |

## Rule 2: each feature resolves to one handling

1. **Model**: the model lists the feature in `ModelInfo.features` and renders it itself.
2. **Engine**: the engine has an exact, model-independent implementation.
3. **Unsupported**: neither; input using it fails with `Error::Unsupported`, naming the feature
   and the index of the input that used it.

Model wins over engine. `Resolution::new(&ModelInfo)` computes the answer once per model; the
engine applies it to every pushed input, and frontends call the same `Resolution::check` to
report errors as input arrives and to advertise capabilities.

Emulated handling (approximate engine implementations such as duration fitting) is a later
third option that clients must allow; no feature uses it yet.

## The table

| Feature | Protocol id | Kind | Engine handling | StyleTTS2 could render |
| --- | --- | --- | --- | --- |
| Voice | `ssml.voice` | control | split units at the change | |
| Language | `ssml.lang` | control | split units at the change | |
| Language detection (`und`) | `ssml.lang.und` | control | — | no |
| Substitution | `ssml.sub` | text | speak the alias in place of the text | |
| Say-as | `ssml.say-as` | text | — (needs a normalizer) | espeak reads some |
| Normalization | `tts.normalize` | text | — (needs a normalizer) | espeak normalizes some |
| Lexicon and lookup | `ssml.lexicon` | text | — | as phonemes |
| Phoneme | `ssml.phoneme` | control | — | IPA, bypassing espeak |
| Rate | `ssml.prosody.rate` | control | — | scale predicted durations |
| Pitch | `ssml.prosody.pitch` | control | — (DSP would be emulated) | no |
| Volume | `ssml.prosody.volume` | audio | — (gain is planned) | |
| Duration | `ssml.prosody.duration` | control | — (fitting would be emulated) | scale predicted durations |
| Emphasis | `ssml.emphasis` | control | — | no |
| Style | `tts.style` | control | — | no |
| Voice stability | `ssml.voice.stability` | control | — | alpha/beta, approximately |
| Provider options | `tts.options` | control | — | no |
| Native input | `tts.native` | control | — | no |
| Break | `ssml.break` | event | split units, insert exact silence, at most 30 s | a duration slot |
| Break strength | `ssml.break.strength` | event | — | no |
| Pause range | `tts.pause` | event | split units, insert the range midpoint; max at most 30 s | a duration slot |
| Mark | `ssml.mark` | event | split units, report the clock | from predicted durations |
| Action | `tts.do` | event | — | no |
| Inserted audio | `ssml.audio` | event | — | |

Protocol ids follow speech.v1 where it defines them (`ssml.prosody.duration`, `tts.style`,
`tts.do`, `tts.pause`, …); the others use its element-based naming and are not yet in the
protocol: `ssml.lang.und`, `ssml.prosody.rate`, `ssml.prosody.pitch`, `ssml.prosody.volume`,
`ssml.break.strength`, `ssml.voice.stability`.

Engine splitting is exact and needs no model timestamps: an event sits where the audio of the
text before it ends. Its cost is prosody: the model sees the text before a break or mark as
finished, and inserted silence is digital. A model that renders an event inline keeps natural
prosody, but must report where the event landed in its audio; without that, the event's time
is unknown and its annotation cannot be given.

## Not built yet: the model-inline path

No model declares a feature, and the engine rejects a model that does, because units do not
yet carry inline markup and step outputs do not report event positions. That transport is
built with its first user (StyleTTS2 breaks as a duration slot, `rate`, or `phoneme`), so a
real model shapes it.

## Frontend-only rules

Protocol structure stays in its frontend: SSML `speak`, `p`, `s`, `tts:turn` (a voice change
with a speaker), voice alias resolution, and the rule that `voice` inside `tts:turn` needs
explicit support.
