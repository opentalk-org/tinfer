// What lets the codec language model run decode steps back to back without the host: every
// slot's state lives on the device, a step samples each slot's next row from the hidden state
// the step before left, fits it to the delay pattern, records it and feeds it back.
#include "common.cuh"
#include "top_k.cuh"

constexpr int kCodebooks = 8;
constexpr int kCodebookSize = 1026;
constexpr int kBeginCode = 1024;
constexpr int kEndCode = 1025;
// Rows a stream goes on for after codebook 0's end code, until the last codebook ends.
constexpr int kTailRows = kCodebooks - 2;
constexpr int kSampleThreads = 256;

// One slot: a stream of rows being generated. The host writes it when the slot is taken and
// reads `count` and `live` back; steps change the rest.
struct Slot {
  int live;           // generating: its rows are recorded and its position advances
  int delay;          // rows accepted so far, up to the number of codebooks
  int countdown;      // rows left after the end code; negative before it
  int count;          // rows recorded
  int fill;           // the position its next row takes in its own table
  int cap;            // rows it may record
  int voice_table;    // the table of the voice prefix it reads
  int prefix_length;  // positions of that prefix
  int tagged;         // the slot whose logits it samples from: itself unless it follows one
  int plain;          // the slot with the same text without tags, or negative
  int top_k;
  float guidance;
  float temperature;
  unsigned int seed;
  int open;           // more of its text is to come: it does not sample the end code
  int held;           // stopped where it is, with rows still to record
};

// A uniform number in (0, 1) for one logit of one row of one stream, the same on every run.
__device__ __forceinline__ float uniform(unsigned int seed, unsigned int row, unsigned int element) {
  unsigned int state = seed ^ (row * 0x9E3779B9u) ^ (element * 0x85EBCA6Bu);
  state ^= state >> 16;
  state *= 0x7FEB352Du;
  state ^= state >> 15;
  state *= 0x846CA68Bu;
  state ^= state >> 16;
  return ((state >> 8) + 0.5f) * (1.0f / 16777216.0f);
}

struct SampleParams {
  unsigned long long slots;    // Slot[]
  unsigned long long logits;   // fp32 [slots, 8 * 1026]
  unsigned long long sampled;  // int32 [slots, 8]
};

// Reduces one value per thread to the block's largest or its sum, in an order that does not
// depend on timing.
__device__ __forceinline__ float block_reduce(float* scratch, float value, bool largest) {
  scratch[threadIdx.x] = value;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      const float other = scratch[threadIdx.x + stride];
      scratch[threadIdx.x] = largest ? fmaxf(scratch[threadIdx.x], other) : scratch[threadIdx.x] + other;
    }
    __syncthreads();
  }
  const float result = scratch[0];
  __syncthreads();
  return result;
}

// Block (slot, codebook): one code from the slot's logits. With a plain twin the logits of
// the audio codes are the plain ones moved `guidance` times the way the tags move them, and
// both slots of the pair draw the same code, as they share the seed. The begin and end codes
// keep the probability the tagged logits give them: moved like the rest, a stream would end
// wherever the plain text, which hears audio its text does not explain, is the surer of the
// two that it goes on. The code is the best of the `top_k` likeliest after each is given
// Gumbel noise, which samples them by their probabilities.
extern "C" __global__ void codeclm_sample(SampleParams p) {
  __shared__ float values[kCodebookSize];
  __shared__ float best_score[kSampleThreads];
  __shared__ int best_code[kSampleThreads];
  const Slot slot = reinterpret_cast<const Slot*>(p.slots)[blockIdx.x];
  const int codebook = blockIdx.y;
  const float* logits = reinterpret_cast<const float*>(p.logits);
  const float* tagged = logits + ((long long)slot.tagged * kCodebooks + codebook) * kCodebookSize;
  if (slot.plain < 0) {
    for (int i = threadIdx.x; i < kCodebookSize; i += blockDim.x) values[i] = tagged[i];
  } else {
    const float* plain = logits + ((long long)slot.plain * kCodebooks + codebook) * kCodebookSize;
    float tagged_top = -INFINITY;
    float guided_top = -INFINITY;
    for (int i = threadIdx.x; i < kCodebookSize; i += blockDim.x) {
      const bool audio = i < kBeginCode;
      values[i] = audio ? plain[i] + slot.guidance * (tagged[i] - plain[i]) : tagged[i];
      if (audio) {
        tagged_top = fmaxf(tagged_top, tagged[i]);
        guided_top = fmaxf(guided_top, values[i]);
      }
    }
    tagged_top = block_reduce(best_score, tagged_top, true);
    guided_top = block_reduce(best_score, guided_top, true);
    float tagged_mass = 0.0f;
    float guided_mass = 0.0f;
    for (int i = threadIdx.x; i < kBeginCode; i += blockDim.x) {
      tagged_mass += __expf(tagged[i] - tagged_top);
      guided_mass += __expf(values[i] - guided_top);
    }
    tagged_mass = block_reduce(best_score, tagged_mass, false);
    guided_mass = block_reduce(best_score, guided_mass, false);
    // The audio codes together weigh what they do in the tagged logits.
    const float shift = tagged_top + __logf(tagged_mass) - guided_top - __logf(guided_mass);
    for (int i = threadIdx.x; i < kBeginCode; i += blockDim.x) values[i] += shift;
  }
  __syncthreads();
  if (slot.open != 0 && threadIdx.x == 0) values[kEndCode] = -INFINITY;
  __syncthreads();
  const bool greedy = slot.temperature <= 1e-5f;
  constexpr int kItems = (kCodebookSize + kSampleThreads - 1) / kSampleThreads;
  int indices[kItems];
  const bool rank = !greedy && slot.top_k < kCodebookSize;
  if (rank) rank_codes<kSampleThreads>(values, indices);
  float score = -INFINITY;
  int code = 0;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const int position = threadIdx.x + j * kSampleThreads;
    if (position >= (rank ? slot.top_k : kCodebookSize)) break;
    const int i = rank ? indices[j] : position;
    const float value = values[i];
    float candidate = value;
    if (!greedy) {
      const float u = uniform(slot.seed, slot.count, codebook * kCodebookSize + i);
      candidate = value / slot.temperature - logf(-logf(u));
    }
    if (candidate > score || (candidate == score && i < code)) {
      score = candidate;
      code = i;
    }
  }
  best_score[threadIdx.x] = score;
  best_code[threadIdx.x] = code;
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride) {
      const float other = best_score[threadIdx.x + stride];
      const int other_code = best_code[threadIdx.x + stride];
      // Equal scores go to the lower code, so the result does not depend on the thread.
      if (other > best_score[threadIdx.x] || (other == best_score[threadIdx.x] && other_code < best_code[threadIdx.x])) {
        best_score[threadIdx.x] = other;
        best_code[threadIdx.x] = other_code;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) reinterpret_cast<int*>(p.sampled)[blockIdx.x * kCodebooks + codebook] = best_code[0];
}

// The int32 arrays a pass reads its rows from; slot rows come first.
struct StepRows {
  unsigned long long tokens;
  unsigned long long codes;
  unsigned long long prefix_table;
  unsigned long long prefix_length;
  unsigned long long own_table;
  unsigned long long position;
  unsigned long long rotary;
};

struct AdvanceParams {
  unsigned long long slots;    // Slot[]
  unsigned long long sampled;  // int32 [slots, 8]
  unsigned long long record;   // int32 [slots, max_rows, 8]: every slot's rows
  StepRows rows;
  int count;
  int max_rows;
  int max_position;
};

// Thread per slot: fits the sampled row to the delay pattern, where codebook c starts c rows
// late and the stream ends a fixed number of rows after codebook 0's end code; records it for
// a live slot; and writes the row the slot feeds this pass. A slot that is not live feeds a
// row too, at the position it stands on, which the row that later really takes it overwrites.
// A held slot feeds its last row again where that row stands: its hidden state stays the one
// its next row is sampled from, so it goes on as if it had not stopped.
extern "C" __global__ void codeclm_advance(AdvanceParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.count) return;
  Slot& slot = reinterpret_cast<Slot*>(p.slots)[index];
  const int* sampled = reinterpret_cast<const int*>(p.sampled) + index * kCodebooks;
  const bool live = slot.live != 0 && slot.held == 0;
  const bool again = slot.live != 0 && slot.held != 0 && slot.count > 0;
  const bool in_delay = slot.delay < kCodebooks;
  int codes[kCodebooks];
  for (int c = 0; c < kCodebooks; ++c) codes[c] = in_delay && c >= slot.delay + 1 ? kBeginCode : sampled[c];
  if (in_delay && live) slot.delay += 1;
  const bool counting = slot.countdown >= 0 && !in_delay && live;
  if (counting) slot.countdown -= 1;
  const bool ended = counting && slot.countdown <= 0;
  if (live && !in_delay && !counting && codes[0] == kEndCode) slot.countdown = kTailRows;
  int* row = reinterpret_cast<int*>(p.record) + ((long long)index * p.max_rows + min(slot.count - again, p.max_rows - 1)) * kCodebooks;
  if (live) {
    for (int c = 0; c < kCodebooks; ++c) row[c] = codes[c];
    slot.count += 1;
  }
  if (again) {
    for (int c = 0; c < kCodebooks; ++c) codes[c] = row[c];
  }
  const int position = min(slot.fill - again, p.max_position);
  reinterpret_cast<int*>(p.rows.tokens)[index] = -1;
  for (int c = 0; c < kCodebooks; ++c) reinterpret_cast<int*>(p.rows.codes)[index * kCodebooks + c] = codes[c];
  reinterpret_cast<int*>(p.rows.prefix_table)[index] = slot.voice_table;
  reinterpret_cast<int*>(p.rows.prefix_length)[index] = slot.prefix_length;
  reinterpret_cast<int*>(p.rows.own_table)[index] = index;
  reinterpret_cast<int*>(p.rows.position)[index] = position;
  reinterpret_cast<int*>(p.rows.rotary)[index] = slot.prefix_length + position;
  if (live) slot.fill += 1;
  if (live) slot.live = !ended && slot.count < slot.cap;
}

struct KeepParams {
  unsigned long long input;   // fp32 [rows, width]
  unsigned long long output;  // fp32 [slots, width]
  unsigned long long target;  // int32 per row: the slot whose state the row becomes, or negative; absent: row r to slot r
  int rows;
  int width;
};

// Keeps the hidden state each slot samples its next row from.
extern "C" __global__ void codeclm_keep(KeepParams p) {
  const long long index = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= (long long)p.rows * p.width) return;
  const int row = index / p.width;
  const int target = p.target == 0 ? row : reinterpret_cast<const int*>(p.target)[row];
  if (target < 0) return;
  reinterpret_cast<float*>(p.output)[(long long)target * p.width + index % p.width] = reinterpret_cast<const float*>(p.input)[index];
}

struct FramesParams {
  unsigned long long record;   // int32 [slots, max_rows, 8]
  unsigned long long windows;  // int32 [windows, 3]: slot, first frame, frames
  unsigned long long output;   // int32 [windows, frames, 8]
  int count;
  int frames;
  int max_rows;
};

// The codes of each window's frames for the codec: frame t takes codebook c from row t + c.
// A window shorter than `frames` repeats its last frame.
extern "C" __global__ void codeclm_frames(FramesParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.count * p.frames * kCodebooks) return;
  const int codebook = index % kCodebooks;
  const int frame = index / kCodebooks % p.frames;
  const int* window = reinterpret_cast<const int*>(p.windows) + index / kCodebooks / p.frames * 3;
  const int row = window[1] + min(frame, window[2] - 1) + codebook;
  const int code = reinterpret_cast<const int*>(p.record)[((long long)window[0] * p.max_rows + row) * kCodebooks + codebook];
  // The codec knows only audio codes; a begin or end code in a frame decodes as its last one.
  reinterpret_cast<int*>(p.output)[index] = min(code, kBeginCode - 1);
}

struct LayerNormParams {
  unsigned long long input;   // fp32 [rows, width]
  unsigned long long weight;  // fp32 [width]
  unsigned long long bias;    // fp32 [width]
  unsigned long long output;  // fp32 [rows, width]
  int rows;
  int width;
};

// Layer norm of fp32 rows for the word pointer head; one block per row.
extern "C" __global__ void codeclm_layer_norm(LayerNormParams p) {
  const float* input = reinterpret_cast<const float*>(p.input) + (long long)blockIdx.x * p.width;
  float sum = 0.0f;
  for (int col = threadIdx.x; col < p.width; col += blockDim.x) sum += input[col];
  const float mean = block_sum(sum) / p.width;
  float squares = 0.0f;
  for (int col = threadIdx.x; col < p.width; col += blockDim.x) squares += (input[col] - mean) * (input[col] - mean);
  const float factor = rsqrtf(block_sum(squares) / p.width + 1e-5f);
  const float* weight = reinterpret_cast<const float*>(p.weight);
  const float* bias = reinterpret_cast<const float*>(p.bias);
  float* output = reinterpret_cast<float*>(p.output) + (long long)blockIdx.x * p.width;
  for (int col = threadIdx.x; col < p.width; col += blockDim.x) output[col] = (input[col] - mean) * factor * weight[col] + bias[col];
}

struct GeluParams {
  unsigned long long values;  // fp32, in place
  int count;
};

extern "C" __global__ void codeclm_gelu(GeluParams p) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= p.count) return;
  float* values = reinterpret_cast<float*>(p.values);
  values[index] = 0.5f * values[index] * (1.0f + erff(values[index] * 0.70710678f));
}
