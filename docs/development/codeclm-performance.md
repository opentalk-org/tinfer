# CodeCLM on one GeForce RTX 5090

At 300 calls p99 time to first audio fell from 118.75 to 78.46 ms. With 64 continuously busy lines, generation
rose from 277.66× to 369.70× real time. With deployment limits unchanged, the highest confirmed sustained
load rose from 670 to 865 paced calls (+29.1%). Raising admission and cache limits enabled 930 calls (+38.8%).

The comparison uses commit `ba586f8b5ea2c6d021b940077d944cc524cd3108` as the reference. Both builds ran the same
in-process [benchmark](../../tinfer/examples/codeclm_bench/README.md) with the same native export on one NixOS
26.11 VM. The GPU had 170 SMs, 32 GB of GDDR7, a 600 W power limit and driver 620.73.04. The guest saw 61 AMD EPYC
7C13 vCPUs. Both release builds used Rust 1.93.0, CUDA 12.8.93, the locked dependencies and
`NVCC_PREPEND_FLAGS=-lineinfo`. The weight file's SHA-256 starts with `a1612e16fac411a4`.

## Warm engine results

The voice was `magda`, with word alignment, carry, temperature 0.8, top-k 50 and the deployment limits of 128 active requests, 256
streams and a 6 GB KV cache. The client starts its clock before creating each stream. TTFA ends on receiving the first nonempty
speech PCM. Playback starts immediately. A stall counts one utterance that ran out of buffered samples at least once. Times exclude
process startup, transport, MP3 encoding and playback hardware.

Pairs read **reference → optimized**. Percentiles use nearest ranks. ×RT counts seconds of speech PCM delivered per wall second.

| Workload | Starts | TTFA p50 ms | p95 ms | p99 ms | ×RT | Stalled |
|---|---:|---:|---:|---:|---:|---:|
| One request at a time | 200 | 62.04 → 52.58 | 63.51 → 53.56 | 63.62 → 54.22 | 9.80 → 11.54 | 0 → 0 |
| 50 simulated calls | 456 | 67.33 → 56.08 | 70.30 → 58.69 | 71.03 → 59.42 | 24.67 → 24.60 | 0 → 0 |
| 100 simulated calls | 896 | 69.27 → 57.70 | 73.91 → 60.95 | 76.23 → 62.67 | 49.40 → 49.32 | 0 → 0 |
| 200 simulated calls | 1,744 | 75.67 → 61.27 | 85.02 → 65.53 | 88.59 → 68.69 | 96.79 → 96.21 | 0 → 0 |
| 300 simulated calls | 2,631 | 87.79 → 67.38 | 109.75 → 74.46 | 118.75 → 78.46 | 147.10 → 145.01 | 0 → 0 |

All requests succeeded, including the greeting ramps. The scripted Polish calls assume equal speaking time on average. Each
75-second window followed a six-second stagger. Including warm-up, the matrix took about 421 → 406 seconds. Repeating 300 calls with
the same seed gave p99 of 117.39 → 78.00 ms.

First speech arrived sooner for 6,576 of 6,577 paired turns including ramps. The exception took 0.16 ms longer at 200 calls.
At 300 calls, greeting p99 fell from 211.51 to 103.74 ms and overall p99 from 188.50 to 97.25 ms. The lower paced ×RT reflects
earlier delivery. Ramp audio inside the window fell from 339.64 to 175.20 seconds. Measured starts generated 10,746.12 →
10,745.64 seconds of speech, of which 53.32 → 45.20 seconds arrived after the window.

## Capacity

Each busy line requested another turn immediately. Windows lasted 30 seconds, or 45 at 128.

| Busy lines | TTFA p50 ms | p95 ms | p99 ms | ×RT | Stalls |
|---|---:|---:|---:|---:|---:|
| 32 | 95.41 → 78.36 | 103.50 → 83.36 | 106.58 → 85.48 | 215.24 → 263.35 | 0 → 0 |
| 64 | 144.58 → 109.17 | 155.45 → 117.73 | 161.19 → 122.75 | 277.66 → 369.70 | 0 → 0 |
| 96 | 195.84 → 146.78 | 212.99 → 159.97 | 221.35 → 165.93 | 309.40 → 413.51 | 0 → 0 |
| 128 | 243.27 → 189.42 | 272.42 → 209.18 | 299.17 → 215.88 | 338.20 → 433.53 | 0 → 0 |
| 160 | 638.60 → 494.95 | 789.68 → 597.40 | 878.16 → 657.39 | 338.45 → 435.02 | 0 → 0 |
| 192 | 1,026.28 → 803.44 | 1,239.14 → 960.66 | 1,411.21 → 1,107.07 | 339.31 → 435.86 | 0 → 0 |
| 224 | 1,398.80 → 1,093.20 | 1,691.76 → 1,338.74 | 1,754.90 → 1,417.03 | 339.32 → 435.73 | 0 → 0 |
| 256 | 1,747.90 → 1,389.94 | 2,276.38 → 1,774.40 | 2,328.51 → 1,831.53 | 341.72 → 438.05 | 0 → 0 |

Throughput flattens at 128 active requests. Keeping 256 outstanding gained 1.0% more throughput and multiplied optimized p99 by
8.5 as callers waited for admission. At 128 busy lines, both builds drew about 600 W. Estimated board energy per second of speech
fell from 1.77 to 1.38 J. At 300 paced calls it rose from 3.65 to 3.91 J. Median memory use fell from 13,652 to 13,180 MiB.

Sustained tests spread greetings over 30 seconds and used five-call increments near the limit. Short results pool two
180-second windows with seeds 42 and 137. Confirmation requires ten minutes with seed 31337. All three must have
zero errors and stalls including ramp and drain, no cache waits and no persistent queue growth. This limit depends on the script.

| Build and limits | Test | Calls | Starts | p50 ms | p95 ms | p99 ms | ×RT |
|---|---|---:|---:|---:|---:|---:|---:|
| Reference, defaults | Short | 670 | 28,626 | 330.89 | 655.22 | 791.28 | 334.47 |
| Reference, defaults | Short | 675 | 28,852 | 443.91 | 745.19 | 862.02 | 336.79 |
| Optimized, defaults | Short | 675 | 28,853 | 118.76 | 143.39 | 157.34 | 336.75 |
| Optimized, defaults | Short | 865 | 37,027 | 353.02 | 664.45 | 775.45 | 431.80 |
| Optimized, defaults | Short | 870 | 37,234 | 544.30 | 1,050.79 | 1,239.70 | 433.41 |
| Reference, defaults | 10 min | 670 | 48,129 | 401.08 | 1,109.77 | 1,351.26 | 336.49 |
| Optimized, defaults | 10 min | 675 | 48,491 | 119.59 | 142.50 | 153.24 | 338.90 |
| Optimized, defaults | 10 min | 865 | 62,038 | 440.50 | 846.29 | 967.40 | 433.77 |
| Optimized, tuned | Short | 930 | 39,778 | 418.02 | 710.66 | 860.62 | 463.52 |
| Optimized, tuned | 10 min | 930 | 66,636 | 487.77 | 775.61 | 865.98 | 465.99 |

The reference rejected 116 requests at 680 with seed 42. Over ten minutes at 675 it rejected 94, with p99 of 1,812 ms.
The optimized engine completed all 50,042 attempts at 675. At 870 it rejected 960 attempts across 552 lines over ten
minutes. At 865, all 105,043 attempts across three seeds succeeded. Requests waiting for first speech averaged 74, 37,
32 and 55 in successive quarters of the long test.

**Tuned limits.** With 240 active requests, 480 streams and 12 GB of cache, median memory use was 19,906 MiB.
At 930 calls all 112,828 attempts across three seeds succeeded. The long test cleared 203 seconds of pending speech.
Callers waiting for first speech averaged 70, 49, 47 and 60 by quarter. Deployment defaults remain unchanged.
At 935 calls, all 69,132 attempts in ten minutes succeeded. P99 reached 1,954 ms at 467.44×. Mean callers waiting for
speech rose from 97 to 193 between minutes one and ten. Pending speech grew by 376.2 seconds. It grew by 117.5 seconds
in the seed 42 short run as well. At 935 calls, raising the batch limit to 248 stalled three turns with seed 137 and
raising it to 256 stalled five with seed 42.

**Greeting bursts.** Both builds passed at 500 calls with a six-second ramp, with p99 falling from 224.71 to 102.85 ms.
At 650 and 800, rejections fell from 244 → 30 and 8,013 → 398. At 650, all 30 occurred during ramp. At 800, 112 occurred
after it. Each failure advances the line after one second, so one caller can have several rejections. With 208 active requests,
416 streams and 10 GB of cache, 650 passed. At 800, the ramp lost 41 requests and admitted greetings had p99 of 2.82 s.
Spreading greetings over 30 seconds with deployment settings eliminated rejections at 650 and 800 in the optimized 60-second
tests. Greeting p99 fell from 1,839 to 166 ms at 650 and from 1,846 to 497 ms at 800. P99 after the ramp was 158 and 373 ms.

**Busy lines with raised limits.** With 188 active requests, 384 streams and 9 GB of cache, throughput at 188 busy lines rose
from 341.68× to 450.83× over 35 seconds. P99 fell from 417.27 to 312.57 ms. Stalled requests fell from 94 in the window and 145
during ramp to zero. A separate 20-second trace showed 235 missed playback deadlines in 219 reference turns. Of these gaps, 78
came immediately after the first 160 ms of audio. The optimized build missed none in 2,525 turns.

With limits of 256 active requests, 512 streams and 12 GB, 208 busy lines delivered 460.09× with no stalls. At 240 lines all 60
stalled turns began during the ramp. At 256 lines throughput reached 471.95× but 155 turns stalled during the ramp and 88
afterwards. A packet trace at 256 found 282 gaps, 137 after 640 ms of audio.

**Mixed traffic.** Every fourth line used the whisper style with guidance. Other lines used adapters `r1`, `s1` and `d1` with no
alignment, character and word alignment respectively across two voices. At 100 paced calls over 45 seconds, p99 went from 88.57 to
74.31 ms. At 64 busy lines over 30 seconds p99 fell from 203.49 to 157.10 ms. Throughput rose from 217.93× to 294.14×. Both
tests had zero errors and stalls.

## Where the time went

The following commands and excerpts are from the optimized engine and the first layer's gate and up projection at 128 rows.

```sh
nsys profile --sample=none --cpuctxsw=none --cuda-graph-trace=node --delay=7 --trace=cuda,nvtx,osrt --output=reports/engine ../../v28/bench harness/config.yaml magda 42 '[["rounds",1,5],["busy",64,4],["busy",128,4]]'
nsys stats -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum,cuda_kern_exec_sum --format csv reports/engine.nsys-rep
ncu --set full --import-source yes --source-folders /root/perf/headers --clock-control boost --metrics dram__bytes_op_read.sum,dram__bytes_op_write.sum,sm__ops_path_tensor_op_hmma_src_fp16_dst_fp32.sum,sm__ops_path_tensor_op_hmma_src_bf16_dst_fp32.sum -k codeclm_w8_async_64 --launch-skip 109 --launch-count 1 -o reports/wide128.ncu-rep ../../v28/tests decode_pass_timing --ignored --test-threads=1 --nocapture
ncu --import reports/wide128.ncu-rep
```

```text
Time (%),Total Time (ns),Instances,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name
21.0,4666811686,94104,49592.1,38432.0,15584,190529,28779.8,codeclm_w8_async_64
11.9,2641692471,91260,28946.9,22400.0,11328,130177,17268.8,codeclm_w8_64_128
11.1,2467326494,100440,24565.2,24480.0,5184,97760,15306.0,codeclm_attend

codeclm_w8_async_64 (152, 1, 2)x(256, 1, 1), Context 1, Stream 13, Device 0, CC 12.0
dram__bytes_op_read.sum                                 Mbyte        50.58
sm__ops_path_tensor_op_hmma_src_fp16_dst_fp32.sum              12750684160
DRAM Throughput                   %        34.95
Duration                         us        82.05
Compute (SM) Throughput           %        72.50
```

Nsight Systems 2026.3.2 traced CUDA graph nodes. For each size, we averaged the sums of kernel durations over launches of the most
frequent decode graph without prompt fills. One stream uses eight padded slots.

| Slots | Launches | W8 ms | Attention ms | RMS norm ms | Sampling µs | Total ms |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 746 → 747 | 2.805 → 2.493 | 0.333 → 0.235 | 0.251 → 0.171 | 82.19 → 6.90 | 3.671 → 3.107 |
| 64 | 664 → 817 | 5.036 → 4.000 | 1.009 → 0.849 | 0.348 → 0.214 | 165.03 → 18.13 | 6.897 → 5.427 |
| 128 | 566 → 584 | 7.439 → 6.472 | 1.681 → 1.386 | 0.539 → 0.321 | 253.56 → 28.80 | 10.424 → 8.705 |

At 128 busy lines, waveform synthesis overlapped model work for 92.8% → 97.1% of the time its kernels were running. It ran alone for
4.18% → 1.13% of wall time. At 208 lines, 2.27% of the optimized trace had no kernel executing. These figures use the union of
kernel intervals, including prompt fills. W8 products and attention used 76.2% and 14.3% of language model kernel time at 208 lines.

Nsight Compute 2026.3.1 verified hardware counters in the VM with a nine-pass Speed of Light capture. Full captures used source
correlation and boost clock control. Kernel timings include replay effects. Latency and capacity runs used neither profiler.

| Operation | Grid in blocks | DRAM read MB | DRAM % | SM % | Time µs |
|---|---:|---:|---:|---:|---:|
| Gate and up, 8 rows | 304 | 49.95 → 49.97 | 78.70 → 84.55 | 20.73 → 22.41 | 36.00 → 33.54 |
| Gate and up, 64 rows | 152 | 50.23 → 50.23 | 50.38 → 58.59 | 51.68 → 60.06 | 56.54 → 48.61 |
| Gate and up, 128 rows | 304 | 50.56 → 50.58 | 30.55 → 34.95 | 64.00 → 72.50 | 93.79 → 82.05 |
| Attention, 64 rows | 512 | 28.57 → 28.57 | 46.58 → 55.86 | 21.38 → 15.32 | 34.78 → 28.99 |
| Last padded Snake, 4 × 64 frames | 30,723 → 30,724 | 31.47 → 31.46 | 47.76 → 73.15 | 75.54 → 57.11 | 37.38 → 24.42 |

- The W8 products decode signed bytes exactly in pairs. Activations retain the BF16 rounding followed by FP16
  conversion. Computing both once saves work across output tiles. At eight rows the gate and up weight staging
  instruction had 721 long scoreboard samples waiting for data. At 128 rows the matrix instruction had 3,486 math
  pipe throttle samples. The 96 registers per thread and shared buffers allow two blocks per SM. The 304 blocks
  occupy 0.89 waves.
- At 208 rows the last block of an 80-row tile only needs 48 rows. Skipping two fragments reduced the gate and up
  operation count from 23.91 to 20.72 billion and replay time from 147.36 to 129.44 µs. All W8 kernels together
  fell from 11.03 to 10.12 ms per decode graph. This comparison isolates the partial tile.
- Attention overlaps key and value reads with computation. Transposing the products puts the four query heads along
  the eight-column dimension. The BF16 operation count at 64 rows fell from 1,610,612,736 to 805,306,368. At 128
  rows a cold replay reads 56.09 MB. Two page buffers limit residency to two blocks per SM. Address loads and waits
  for shared fragments remain visible in source samples.
- One block reduces each 2,560-element RMS row with the original summation order. The reference required the entire
  grid to be resident. Its measured 12 blocks per SM and four blocks per large row limited it to 504 padded rows,
  or `max_batch=188` with two tracks and 128 prompt rows.
- A stable radix sort replaces the quadratic top-k ranking loop. The original code index still determines the random
  draw and breaks ties.
- Decoder kernels combine convolution taps in order, apply Snake after the sum and avoid intermediate writes. The
  upsampler keeps cuBLAS for the single-window shapes where it splits the reduction and for large panels where it
  wins on throughput. An isolated 16-frame window took 1.04 → 0.47 ms. Four 64-frame windows took 3.19 → 1.91 ms.

## Hardware ceilings

[The calculator](../../tinfer/examples/codeclm_bench/roofline.py) reads tensor shapes from the export.
[NVIDIA's architecture whitepaper, Table 3](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=47)
gives 1,792 GB/s and 209.5 TFLOP/s for dense FP16 tensor operations with FP32 accumulation at 2,407 MHz. An
independent streaming read measured 1,697.6 GB/s. Eight independent accumulator chains reached 253.14 TFLOP/s at
2,910 MHz, consistent with clock scaling. The two peaks were measured separately. Sustained inference clocks vary
with the power limit.

The 36 layers have 2,560 × 6,144 QKV, 4,096 × 2,560 output, 2,560 × 19,456 gate and up, and 9,728 × 2,560 down matrices.
Their 3,633,315,840 weight bytes exceed the 96 MiB L2 cache. With one read per pass and perfect overlap, ideal W8 time for
B rows is the larger of 2.028 ms and 0.03469 × B ms. The crossover is 58.45 rows.

One warm prompt pass and 15 generation steps cover the seven-frame delay across eight codebooks, four emitted frames and four held
frames. Sixteen weight reads alone take 32.44 ms at rated bandwidth. Across five profiled single requests, median W8 time through
the first chunk fell from 45.98 to 40.14 ms. Within the optimized GPU interval of 52.73 ms, attention took 3.39 ms, normalization
2.74 ms, sampling 0.11 ms, other model kernels 3.25 ms, gaps 2.66 ms and the decoder 0.43 ms. Medians need not sum to the total.

The optimized eight-slot decode graph averaged 1,458 GB/s of effective weight reads, 81.3% of rated bandwidth. At 128 and 208 slots
it did 143.7 and 149.3 useful TFLOP/s, 68.6% and 71.3% of the rated dense arithmetic rate.

At 24 kHz and 960 samples per frame, W8 arithmetic alone permits 1,153× real time at 25 frames per second. The timing test
reads 250 shared and 101 private positions, including the current one. This costs 207.03 MFLOP per row and 36.86 MB of
shared KV data plus 14.89 MB per row. One 543.59 MFLOP waveform decode per frame brings the arithmetic ceiling to 1,045×.
The 84.05 MB FP32 audio head, normalization, sampling, alignment and CPU work still consume time.

The workload estimates count W8 rows including padding and prompts and convolution work including overlapping windows.
Divide the rated or calibrated dense rate by this cost and by 25. Graphs count at launch. Moving the trace window within
client timing bounds gives rated estimates of 758–761× and 718–723× at 128 and 208 busy lines respectively.

| Workload | W8 rows per frame | Decoded per emitted | GFLOP/frame | Upper estimates ×RT | Measured ×RT | Achieved |
|---|---:|---:|---:|---:|---:|---:|
| 128 busy | 1.360 | 2.128 | 11.04 | 759 / 917 | 433.53 | 57.1% / 47.3% |
| 208 busy | 1.429 | 2.269 | 11.62 | 721 / 871 | 459.03 | 63.7% / 52.7% |
| 930 paced | 1.360 | 2.126 | 11.04 | 759 / 917 | 465.99 | 61.4% / 50.8% |

These estimates still omit attention, unpacking weights and non-tensor instructions. At 208 lines the GPU ran near its 600 W limit
at about 2,662 MHz. The arithmetic calibration sustained a higher clock in isolation.

At 240 rows, Nsight Compute measured 74.8% SM throughput on the gate and up projection and 71.2% DRAM throughput on
attention. Moving to 248 rows raises the useful row count by 3.3%, but the last 16-row fragment has eight idle rows.
Gate and up work rises from 23.91 to 25.50 GFLOP and the grid from 456 to 608 blocks. At 256 the work is still 25.50 GFLOP.

The 930-call estimate uses a ten-second trace and throughput from the unprofiled ten-minute run. Of 523 steps, 496
included prompt work. W8 products used 75.7% of model kernel time and attention 14.7%. Waveform kernels overlapped
the model 96.3% of their time. Just 2.1% of the interval had no GPU kernel running. Median step spacing was 18.21 ms.

## Correctness

Eight fixed-seed cases produced identical PCM for all 907,200 float32 samples. Chunk lengths, source spans, alignment, timestamps,
marks, breaks and flush events matched. The cases exercised incremental input, carry, guidance, greedy and top-k sampling, Polish
and English, voice switching and adapters of ranks 64 and 128. Cancellation also completed.

| Independent check | Observed result |
|---|---|
| Guided and plain sampler, ties, signed zeros and cutoff edges | 147,456 identical codes |
| Network replay, 39 row counts through 384, plain and mixed adapters | 108,778,336 identical float32 values |
| Extended replay, 24 row counts through 1,152 | 329,759,232 identical float32 values against a split reference |
| Decoder at all 40 streaming window shapes | 3,363,840 identical float32 samples |
| Compute Sanitizer on attention, W8, RMS norm and decoder kernels | No reported memory, race or synchronization errors |
| CPU tests, GPU CodeCLM tests including ignored fixtures, summary tests | 104, 40 and 5 passed respectively |

For the extended check the reference could not reserve the largest grid. The control ran its original independent row reductions in
groups of 192 and matched the untouched reference on the ordinary replay. All reference timings use the unmodified engine.

An independent PyTorch FP32 calculation used the exported weights. Both builds showed the same worst relative logit errors of
0.0009593 without an adapter and 0.0009621 with `r1`. Greedy agreement with that calculation was 287/292 and 289/292. Decoder
relative error was 0.0004745 on both. This comparison starts from the native export.

### What changes when the schedule changes

At 300 calls, rerunning the untouched reference changed 3 of 2,931 durations. Rerunning the optimized build changed none. Across the
four paced windows, 16 of 6,377 paired utterances including ramps differed in duration. Two turns shared a seed. For all 15 seeds,
the untouched arithmetic reproduced both durations by varying the number of padded slots. At each of 8, 16, 24, 32, 40 and 48 slots,
PCM and events matched byte for byte across 90 replays and 10,292,160 speech samples.

The default capacity sweep and three seeds at 675 calls yielded 108,230 paired successes. Twelve differed in duration.
The reference reproduced both lengths for every pair by changing the padded size. Across 176 replays at 8 through 128
slots, all events and 19,991,040 speech samples matched between builds at each size.

The FP32 output projection uses cuBLAS. With identical hidden inputs it returned three distinct rows across 32 batch sizes,
differing from the eight-slot result by at most 0.0000291. Both builds returned the exact same row at every matching size. A change
in rounding can change the winning code and subsequent audio.

All 2,291 paired utterances in the mixed benchmark matched in duration. Separately, ten guided whisper replays at fixed sizes and 32
replays with varying slot counts matched on events and all 5,139,840 speech samples.

We also replayed two independent 300-call schedules on both builds. Each replay used the recorded commands and numbers of completed
decoder jobs. At a fixed schedule both builds produced identical word spans, open-word flags and chunk boundaries. Direct byte
comparisons matched all 5,315,424 code entries and 598,458,240 post-fade PCM samples across the 5,862 timed turns.

Between independent schedules, 25 of the 2,931 paired utterances had different code sequences and 11 changed length. Word alignment
metadata differed for 855. In 838 the position history was identical. All differences in these 838 involved words still open on at
least one schedule, with the same text and start time but end times 40–120 ms apart. At identical codes and decoder batch shapes,
all 75,251,520 samples compared across 5,224 corresponding chunks matched.

Among the 2,906 turns with matching codes, 2,801 had some PCM differences. Every differing chunk had a different decoder batch size
or window length. Across the matching-code turns, the pooled RMS difference was 0.000246 against signal RMS 0.1264, a ratio of 54.2
dB. The largest absolute sample difference was 0.1991. Both builds reproduced both outcomes on the corresponding schedules.

The four paced runs flagged 43 → 45 loud endings including ramps. This diagnostic fires when the RMS level of the final 80 ms before
fade-out exceeds a quarter of the overall level. No take was marked lost, cut, unsaid or out of pace. The checks cover numerical and
streaming parity. They do not include subjective listening scores.

## Reproduction

Copy `tinfer/examples` into a clean reference checkout. Follow the [benchmark instructions](../../tinfer/examples/codeclm_bench/README.md)
with `NVCC_PREPEND_FLAGS=-lineinfo` in the same CUDA shell. Keep all model and voice files identical.

Use `vast-rentals search --vm` and `vast-rentals rent --vm`. Verify counters with a Speed of Light capture.
Name the optimized example `v28/bench` and the library test executable `v28/tests`. Find the latter by running
`cargo test --release --locked --features cuda --lib --no-run` in `tinfer`. Set `TINFER_CODECLM_WEIGHTS` and
`TINFER_CODECLM_REFERENCE` to the native weights and reference tensors. Use fresh `reports/` and `harness/config.yaml`
under each profiling directory. Use the same CUDA source paths as at compile time. Import the report with
[Nsight Compute](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html) and export the
[Systems trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) to SQLite. Group nodes by graph
launch correlation ID and read the slot count from the sampler's grid X.

Three quick checks took 52–53 → 51 seconds each including model startup. At 64 busy lines the medians were 278.20× → 372.57×
(+33.9%). The full range divided by the median was 0.28% → 0.72%. The longer 30-second window measured a 33.1% gain. Use the full
matrix for p99. The quick check has ten single requests.
