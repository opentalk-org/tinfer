# CodeCLM engine benchmark

Run inside the CUDA development shell on a machine with one GPU. Point the CodeCLM model
in a copy of `deploy/config.yaml` at a complete native export. Keep the same model files,
configuration and GPU across builds. Both examples call the engine in process. They leave
all network listeners closed.

```sh
nix develop .#cuda
cd tinfer
cargo build --locked --release --features cuda --example codeclm_bench --example codeclm_parity
bench=target/release/examples/codeclm_bench
"$bench" /path/to/config.yaml magda 42 '[["rounds",1,10],["calls",50,15],["busy",64,15]]' > quick.jsonl
python3 examples/codeclm_bench/summary.py quick.jsonl
```

The example loads the model once, synthesizes a warm-up utterance and prints the time
to readiness on stderr. Each plan is a JSON tuple of mode, concurrent lines and length.
Results go to stdout as one JSON record per completed plan. The quick run checks direction.
Use a longer run for tail latency.

Save a quick run from each build and compare the same plans, voice and seed.

```sh
python3 examples/codeclm_bench/summary.py --compare baseline.jsonl candidate.jsonl
```

Negative TTFA changes and positive busy ×RT changes are improvements. Stalls and errors
show the counts in each run, including the ramp. Check these counts first. Rejecting work
can make the remaining requests look faster. Use the plain summary to check the queue
and engine counters. See the [RTX 5090 results](../../../docs/development/codeclm-performance.md)
for the measurements and workload limits.

```sh
"$bench" /path/to/config.yaml magda 42 '[
  ["rounds",1,200],
  ["calls",50,75],["calls",100,75],["calls",200,75],["calls",300,75]
]' > matrix.jsonl
python3 examples/codeclm_bench/summary.py matrix.jsonl

"$bench" /path/to/config.yaml magda 42 '[
  ["busy",32,30],["busy",64,30],["busy",96,30],["busy",128,45],
  ["busy",160,30],["busy",192,30],["busy",224,30],["busy",256,30],
  ["calls",500,60],["calls",650,60],["calls",800,60]
]' > capacity.jsonl
python3 examples/codeclm_bench/summary.py capacity.jsonl
```

- `rounds` runs the specified number of utterances per line, back to back.
- `calls` measures seconds after a six-second stagger. Each line cycles through a greeting,
  a question and two varied Polish replies. The next request is due after the audio duration
  plus the other speaker's turn. The turn duration uses the viewer's lognormal spread of
  0.8 and mean caller share of 50%. The seed sets an independent sequence per line.
- `steady` runs the same calls with a 30-second stagger, about one script cycle.
  Use this mode to test sustainable capacity separately from a burst of greetings.
- `busy` measures seconds after a three-second ramp. Each line requests another utterance
  as soon as the previous one completes. This measures generation capacity.

On paced lines the next start is scheduled from the prior start, using generated speech
duration plus a simulated caller reply. Each line waits for its own request to finish
before starting another. A failed request advances the script after a one-second gap.
Errors count attempts, so one line can contribute several when overloaded.

TTFA includes stream creation, admission, text processing, inference and delivery of the
first nonempty speech PCM. Percentiles use nearest ranks among successful starts in the
window. Playback starts immediately. A stall counts a request that ran out of playable
audio before its next chunk. The report sums the missing milliseconds across those gaps.
Throughput in ×RT is successful speech seconds delivered inside the window per wall second,
including arrivals from earlier starts. It excludes inserted silence, failed utterances and
audio delivered after the window. Streams finish normally after the last measured start.

Inspect errors and stalls during the ramp as well as the measured interval when bracketing
sustainable load. Increase the number of paced lines until requests fail, playback stalls
or the number of outstanding requests keeps growing. The four in-flight counts are
time-weighted averages by quarter of the measured interval. `Δbacklog_s` is the change
in pending speech. It subtracts speech delivered in the window from the full speech
duration of successful starts in the window. A positive value means the engine took
on more work than it delivered. Check the queue trend and repeat near the boundary.
The raw records retain every start and end relative to the window, with negative times during
the ramp. The engine counters span ramp, measurement and drain. A suspect take is a model
diagnostic and can occur even for identical output on both builds.

On the reference 5090, allow about one minute including model startup for the quick
check, seven minutes for the matrix and eight minutes for the separate capacity sweep.
The last three windows of the sweep test greeting bursts. Check for stream-limit
errors even if the steady part of the window looks healthy.

For each sustained load, run two three-minute windows and a ten-minute confirmation
with a third seed. Allow about 18 minutes including ramps, startup and drain. With
deployment settings the reference passed at 670 calls and the optimized build at
865. The reference also passed both short tests at 675, then rejected 94 requests
in the longer run.

```sh
config=/path/to/config.yaml
calls=670
for seed in 42 137
do
  "$bench" "$config" magda "$seed" "[[\"steady\",$calls,180]]" > "steady-$calls-$seed.jsonl"
done
"$bench" "$config" magda 31337 "[[\"steady\",$calls,600]]" > "steady-$calls-31337.jsonl"
python3 examples/codeclm_bench/summary.py "steady-$calls-42.jsonl" "steady-$calls-137.jsonl" "steady-$calls-31337.jsonl"
```

Keep the two builds' output files in separate directories. To measure a change to
admission limits, make a second copy of the configuration. Change only `max_batch`,
`max_streams` and `settings.cache_gb` in the CodeCLM model entry. Record all three
settings alongside each run. For the optimized 930-call test use `calls=930`,
`max_batch: 240`, `max_streams: 480` and `cache_gb: 12.0`. Raising `max_batch`
can delay later chunks enough to stall playback, even when throughput improves.

## Hardware limits

Use Python 3.11 or later to read the dimensions and tensor sizes from the native export.

```sh
python3 examples/codeclm_bench/roofline.py /path/to/codeclm
```

The estimate uses the RTX 5090's 1,792 GB/s and dense FP16 tensor operations with
FP32 accumulation at 209.5 TFLOP/s from [NVIDIA's architecture whitepaper, Table 3](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47).
The table assumes a single read of the 8-bit weights per pass, perfect overlap of
arithmetic with memory traffic and one useful codec frame per row. It omits padding,
prompt tokens, context reads, alignment, sampling, waveform decoding and host work.
The separate arithmetic estimate adds attention at the native timing test's context
length and counts all decoder convolution taps at their actual upsampling rates.
Both are optimistic bounds. The measured workload also pays for overlapping codec
windows, the codebook delay, and empty rows in partially occupied batches.
Paced lines often leave the GPU below its throughput limit because speakers take turns.

## Fixed-seed audio check

The parity example uses the `magda` and `best` voices and `r1`, `s1` and `d1` adapters.
Run the same example against each build with separate output directories.

```sh
target/release/examples/codeclm_parity /path/to/config.yaml candidate
diff -rq baseline candidate
```

Compare raw little-endian float32 audio and each chunk's size, source range, timing,
alignment and events. Keep seed and inputs fixed. The example also exercises cancellation.
For performance measurements, run one build at a time without a profiler attached.
