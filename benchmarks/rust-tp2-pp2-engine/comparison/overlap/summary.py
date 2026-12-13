"""Summarize complete interleaved trials, relative to each workload's baseline."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys


def read(name):
    with Path(__file__).with_name(name + ".csv").open() as f:
        return list(csv.DictReader(f))


def summarize():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["mode", "point", "output", "schedule", "median_tok_s",
                     "delta_pct", "max_token_differences", "short_ttft_ms", "long_ttft_ms"])
    for file in ("mixed", "pp", "tp2", "tp4", "decode", "only", "longfirst", "order"):
        groups = defaultdict(lambda: defaultdict(list))
        for row in read(file):
            if file in ("order", "longfirst"):
                row.update(mode=file + "_" + row["order"], point=row["count"],
                           schedule="balanced" if row["balanced"] == "true" else "original",
                           mismatches_vs_baseline=row["mismatches"])
            key = row["mode"], row["point"], row["output"]
            groups[key][row["schedule"]].append(row)
        for key, schedules in groups.items():
            for name, trials in schedules.items():
                assert sorted(int(r["trial"]) for r in trials) == [1, 2, 3]
                rate = median(float(r["tokens_per_s"]) for r in trials)
                base = median(float(r["tokens_per_s"]) for r in schedules["original"])
                mismatches = max(int(r["mismatches_vs_baseline"]) for r in trials)
                times = [median(float(r[k]) for r in trials) if file in ("order", "longfirst") else ""
                         for k in ["short_mean_ttft_ms", "long_mean_ttft_ms"]]
                writer.writerow([*key, name, rate, round(100*(rate/base-1), 2), mismatches, *times])


if __name__ == "__main__":
    summarize()
