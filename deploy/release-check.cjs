// Checks a running server before it takes traffic: every text of a file is spoken at a given
// load, and the run fails on any error, on a stream whose listener ran out of audio, and on
// more takes that look wrong than allowed. The texts are the caller's own, one a line.
//
//   node deploy/release-check.cjs HOST:50051 http://HOST:9184/metrics VOICE TEXTS.txt WIDTH MAX_SUSPECT_PERCENT
const fs = require("fs");
const path = require("path");
const modules = path.join(__dirname, "../viewer/node_modules");
const grpc = require(path.join(modules, "@grpc/grpc-js"));
const loader = require(path.join(modules, "@grpc/proto-loader"));

const [host, metricsUrl, voice, textsFile, width, maxSuspect] = process.argv.slice(2);
if (maxSuspect === undefined) {
  console.error("usage: release-check.cjs HOST:PORT METRICS_URL VOICE TEXTS.txt WIDTH MAX_SUSPECT_PERCENT");
  process.exit(2);
}
const proto = path.join(__dirname, "../tinfer/proto");
const definition = loader.loadSync(path.join(proto, "speech/v1/speech.proto"), { keepCase: true, longs: Number, oneofs: true, includeDirs: [proto] });
const Service = grpc.loadPackageDefinition(definition).speech.v1.SpeechService;
const client = new Service(host, grpc.credentials.createInsecure());
const config = { model: "tinfer/codeclm", default_voice: "tinfer/" + voice, output: { codec: "pcm", container: "raw", sample_rate_hz: 24000, channels: 1, sample_format: "s16le" } };
const escaped = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const texts = fs.readFileSync(textsFile, "utf8").split("\n").map((line) => line.trim()).filter(Boolean);

// The server's own counters, read before and after: what it saw of the run.
async function counters() {
  const body = await (await fetch(metricsUrl)).text();
  const sum = (name) => body.split("\n").filter((line) => line.startsWith(name)).reduce((total, line) => total + Number(line.split(" ").pop()), 0);
  return { first: sum("tinfer_first_audio_seconds_sum"), streams: sum("tinfer_first_audio_seconds_count"), takes: sum("tinfer_takes_total"), suspect: sum("tinfer_suspect_takes_total"), stalled: sum("tinfer_stalled_seconds_sum"), failed: sum('tinfer_streams_total{outcome="error"}') };
}

function speak(text) {
  return new Promise((resolve) => {
    const started = Date.now();
    let first = null, bytes = 0, error = null;
    const call = client.SynthesizeStream({ config, ssml: `<speak>${escaped(text)}</speak>` });
    call.on("data", (event) => {
      if (event.audio) {
        first ??= Date.now() - started;
        bytes += event.audio.length;
      }
    });
    call.on("error", (failure) => { error = failure.details; });
    call.on("end", () => resolve({ first, bytes, error }));
  });
}

async function worker(queue, results) {
  for (let text = queue.pop(); text !== undefined; text = queue.pop()) {
    results.push(await speak(text));
  }
}

async function main() {
  const before = await counters();
  const queue = [...texts].reverse();
  const results = [];
  await Promise.all(Array.from({ length: Number(width) }, () => worker(queue, results)));
  const after = await counters();

  const errors = results.filter((result) => result.error !== null);
  const silent = results.filter((result) => result.error === null && result.bytes === 0);
  const firsts = results.map((result) => result.first).filter((first) => first !== null).sort((a, b) => a - b);
  const quantile = (q) => firsts[Math.min(firsts.length - 1, Math.floor(q * firsts.length))];
  const takes = after.takes - before.takes;
  const suspect = (100 * (after.suspect - before.suspect)) / takes;
  const stalled = after.stalled - before.stalled;
  console.log(`texts ${texts.length}  errors ${errors.length}  no audio ${silent.length}`);
  // The client's times include the network and its own reading; the server's are from a
  // stream's first text to its first audio.
  console.log(`first audio ms at the client  p50 ${quantile(0.5)}  p95 ${quantile(0.95)}  max ${firsts[firsts.length - 1]}`);
  console.log(`first audio ms in the server  mean ${((1000 * (after.first - before.first)) / (after.streams - before.streams)).toFixed(0)}`);
  console.log(`takes ${takes}  suspect ${suspect.toFixed(1)}%  stalled ${stalled.toFixed(2)} s  failed streams ${after.failed - before.failed}`);
  errors.slice(0, 5).forEach((result) => console.log("error:", result.error));
  const passed = errors.length === 0 && silent.length === 0 && stalled === 0 && after.failed === before.failed && suspect <= Number(maxSuspect);
  console.log(passed ? "PASS" : "FAIL");
  process.exit(passed ? 0 : 1);
}

main();
