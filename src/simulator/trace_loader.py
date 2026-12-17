from __future__ import annotations

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence


def load_trace_from_json(path: str | Path) -> list[float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(
        isinstance(x, (int, float)) for x in data
    ):
        raise ValueError("trace JSON must be a list of numbers")
    return [float(x) for x in data]


def load_trace_from_azure_csv(
    path: str | Path,
    day: str = "2024-05-14",
    window_minutes: int = 5,
) -> list[float]:
    from collections import Counter
    from datetime import datetime

    windows_per_day = (24 * 60) // window_minutes
    window_counts: Counter[int] = Counter()
    total = 0

    with Path(path).open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ts = row["TIMESTAMP"].strip()
            if not ts.startswith(day):
                continue
            total += 1
            dt = datetime.fromisoformat(ts.split("+")[0])
            window_idx = (dt.hour * 60 + dt.minute) // window_minutes
            window_counts[window_idx] += 1

    if total == 0:
        raise ValueError(f"no rows found for day {day!r} in {path}")

    counts = [window_counts.get(i, 0) for i in range(windows_per_day)]
    avg = sum(counts) / len(counts)
    multipliers = [round(c / avg, 4) if avg > 0 else 0.0 for c in counts]
    return multipliers


def busiest_windows(trace: Sequence[float], count: int = 10) -> list[float]:
    if count >= len(trace):
        return list(trace)
    threshold = sorted(trace, reverse=True)[count - 1]
    picked = [m for m in trace if m >= threshold]
    return picked[:count]


@dataclass(frozen=True, slots=True)
class WindowAggregate:
    window_idx: int
    per_type_arrivals: dict[str, float]
    per_type_mean_input: dict[str, float]
    per_type_mean_output: dict[str, float]
    total_requests: float


def load_azure_windows(
    csv_path: str | Path,
    day: str = "2024-05-14",
    window_minutes: int = 5,
) -> list[WindowAggregate]:
    from analysis.bucketing import ALL_TEXT_TYPES, BucketingConfig, classify_request

    config = BucketingConfig()
    windows_per_day = (24 * 60) // window_minutes

    raw: dict[tuple[int, str], list[tuple[int, int]]] = defaultdict(list)

    with Path(csv_path).open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            ts = row["TIMESTAMP"].strip()
            if not ts.startswith(day):
                continue
            dt = datetime.fromisoformat(ts.split("+")[0])
            w_idx = (dt.hour * 60 + dt.minute) // window_minutes
            ctx = int(row["ContextTokens"])
            gen = int(row["GeneratedTokens"])
            qtype = classify_request(ctx, gen, config)
            raw[(w_idx, qtype)].append((ctx, gen))

    if not raw:
        raise ValueError(f"no rows found for day {day!r} in {csv_path}")

    result: list[WindowAggregate] = []
    for w in range(windows_per_day):
        arrivals: dict[str, float] = {}
        mean_inp: dict[str, float] = {}
        mean_out: dict[str, float] = {}
        total = 0.0

        for qtype in ALL_TEXT_TYPES:
            entries = raw.get((w, qtype), [])
            count = len(entries)
            arrivals[qtype] = float(count)
            total += count
            if count > 0:
                mean_inp[qtype] = sum(e[0] for e in entries) / count
                mean_out[qtype] = sum(e[1] for e in entries) / count
            else:
                mean_inp[qtype] = 0.0
                mean_out[qtype] = 0.0

        result.append(WindowAggregate(
            window_idx=w,
            per_type_arrivals=arrivals,
            per_type_mean_input=mean_inp,
            per_type_mean_output=mean_out,
            total_requests=total,
        ))

    return result


def apply_ewma(
    windows: list[WindowAggregate],
    alpha: float = 0.3,
) -> list[WindowAggregate]:
    if not windows:
        return []

    types = list(windows[0].per_type_arrivals.keys())

    forecasts: list[WindowAggregate] = [windows[0]]

    prev_arr = {t: windows[0].per_type_arrivals[t] for t in types}
    prev_inp = {t: windows[0].per_type_mean_input[t] for t in types}
    prev_out = {t: windows[0].per_type_mean_output[t] for t in types}

    for t in range(1, len(windows)):
        actual = windows[t - 1]
        f_arr: dict[str, float] = {}
        f_inp: dict[str, float] = {}
        f_out: dict[str, float] = {}

        for qtype in types:
            f_arr[qtype] = alpha * actual.per_type_arrivals[qtype] + (1 - alpha) * prev_arr[qtype]
            f_inp[qtype] = alpha * actual.per_type_mean_input[qtype] + (1 - alpha) * prev_inp[qtype]
            f_out[qtype] = alpha * actual.per_type_mean_output[qtype] + (1 - alpha) * prev_out[qtype]

        forecasts.append(WindowAggregate(
            window_idx=windows[t].window_idx,
            per_type_arrivals=f_arr,
            per_type_mean_input=f_inp,
            per_type_mean_output=f_out,
            total_requests=sum(f_arr.values()),
        ))

        prev_arr = f_arr
        prev_inp = f_inp
        prev_out = f_out

    return forecasts