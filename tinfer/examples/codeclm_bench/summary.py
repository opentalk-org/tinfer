"""Print one row per benchmark window from the JSON lines on stdin or in the named files."""

import argparse
import fileinput
import json
import math
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Sample:
    line: int
    step: int
    prompt: int
    seed: int
    start_ms: float
    end_ms: float
    ttfa_ms: float | None
    stall_ms: float
    speech_ms: float
    delivered_ms: float
    error: str | None


@dataclass(frozen=True)
class Run:
    plan: tuple[str, int, int]
    voice: str
    seed: int
    elapsed_ms: float
    counters: dict[str, int]
    samples: list[Sample]


@dataclass(frozen=True)
class Metrics:
    successes: int
    ttfa: tuple[float, float, float]
    speed: float
    stalls: int
    stall_ms: float
    errors: int
    ramp_errors: int
    ramp_stalls: int
    backlog_change_s: float


def parse(line: str) -> Run:
    payload = json.loads(line)
    samples = [Sample(**s) for s in payload.pop("samples")]
    return Run(plan=tuple(payload.pop("plan")), samples=samples, **payload)


def percentile(ordered: list[float], share: float) -> float:
    return ordered[math.ceil(share * len(ordered)) - 1] if ordered else math.nan


def outstanding(run: Run) -> str:
    """Time-weighted requests in flight per quarter, including those spanning a boundary."""
    width = run.elapsed_ms / 4
    counts = []
    for quarter in range(4):
        start = quarter * width
        end = start + width
        occupied = sum(max(0, min(s.end_ms, end) - max(s.start_ms, start)) for s in run.samples)
        counts.append(f"{occupied / width:.1f}")
    return "/".join(counts)


def metrics(run: Run) -> Metrics:
    measured = [s for s in run.samples if 0 <= s.start_ms < run.elapsed_ms]
    successful = [s for s in measured if s.error is None]
    waits = sorted(s.ttfa_ms for s in successful)
    ttfa = percentile(waits, 0.50), percentile(waits, 0.95), percentile(waits, 0.99)
    stalls = [s.stall_ms for s in successful if s.stall_ms > 0]
    delivered = sum(s.delivered_ms for s in run.samples if s.error is None)
    speed = delivered / run.elapsed_ms
    # Each successful start adds its full utterance. Ramp turns can deliver speech
    # during the window and work started in the window can finish after the cutoff.
    backlog_change_s = (sum(s.speech_ms for s in successful) - delivered) / 1000
    errors = len(measured) - len(successful)
    ramp_errors = sum(s.error is not None and s.start_ms < 0 for s in run.samples)
    ramp_stalls = sum(s.stall_ms > 0 and s.start_ms < 0 for s in run.samples)
    return Metrics(len(waits), ttfa, speed, len(stalls), sum(stalls), errors, ramp_errors, ramp_stalls, backlog_change_s)


def summarize(run: Run) -> str:
    mode, lines, _ = run.plan
    m = metrics(run)
    p50, p95, p99 = m.ttfa
    flags = " ".join(f"{key.removeprefix('tinfer_')}={value}" for key, value in run.counters.items() if value)
    return (
        f"{mode:6} {lines:4} {m.successes:6} {p50:8.2f} {p95:8.2f} {p99:8.2f} "
        f"{m.speed:7.2f} {m.stalls:6} {m.stall_ms:9.2f} {m.errors:6} {m.ramp_errors:8} {m.ramp_stalls:10}  "
        f"{outstanding(run):23} {m.backlog_change_s:+10.2f}  {flags}"
    )


def compare(before: Run, after: Run) -> str:
    if (before.plan, before.voice, before.seed) != (after.plan, after.voice, after.seed):
        raise ValueError("Both runs must use the same plans, voice and seed")
    mode, lines, _ = before.plan
    a, b = metrics(before), metrics(after)
    pairs = zip((*a.ttfa, a.speed), (*b.ttfa, b.speed), strict=True)
    changes = " ".join(f"{y / x - 1:+8.1%}" if x > 0 and math.isfinite(y) else "     n/a" for x, y in pairs)
    stalls = f"{a.stalls + a.ramp_stalls}->{b.stalls + b.ramp_stalls}"
    errors = f"{a.errors + a.ramp_errors}->{b.errors + b.ramp_errors}"
    return f"{mode:6} {lines:4} {changes} {stalls:>12} {errors:>12}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", action="store_true", help="compare two JSONL files in baseline, candidate order")
    parser.add_argument("files", nargs="*")
    args = parser.parse_args()
    if args.compare:
        if len(args.files) != 2:
            parser.error("--compare requires a baseline and a candidate")
        print("mode   load      p50      p95      p99      xRT       stalls       errors  (including ramp)")
        with Path(args.files[0]).open() as before, Path(args.files[1]).open() as after:
            for old, new in zip(before, after, strict=True):
                print(compare(parse(old), parse(new)))
        return
    print(
        "mode   load     ok   p50_ms   p95_ms   p99_ms     xRT stalls  stall_ms errors ramp_err ramp_stall  "
        "in_flight_by_quarter     Δbacklog_s  counters"
    )
    for line in fileinput.input(files=args.files, encoding="utf-8"):
        print(summarize(parse(line)))


if __name__ == "__main__":
    main()
