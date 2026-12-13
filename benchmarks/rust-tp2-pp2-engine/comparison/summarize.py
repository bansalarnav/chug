"""Read raw trial files from the specified directory and produce medians."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
groups = defaultdict(dict)
for phase in ["decode", "prefill"]:
    for impl in ["rust", "vllm"]:
        with (root / f"{impl}-{phase}.csv").open() as f:
            for row in csv.DictReader(f):
                assert row["phase"] == phase
                key = (phase, int(row["concurrency"]), int(row["input_tokens"]),
                       int(row["output_tokens"]))
                assert key[3] == (128 if phase == "decode" else 1)
                assert key[2] == 128 if phase == "decode" else key[1] == 1
                engine = row["engine"]
                trial = int(row["trial"])
                trials = groups[key].setdefault(engine, {})
                assert trial not in trials
                trials[trial] = float(row["tok_s"])
                tokens = key[1]*key[3] if phase == "decode" else key[2]
                assert abs(trials[trial]*float(row["elapsed_s"])-tokens) < 0.1

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["phase", "concurrency", "input_tokens", "output_tokens", "vllm",
                 "original", "split", "split_vs_original_pct", "split_vs_vllm_pct"])
for key, data in sorted(groups.items()):
    assert all(set(v) == {0, 1, 2} for v in data.values())
    v, orig, split = (statistics.median(data[name].values())
                      for name in ("vllm", "original", "split"))
    writer.writerow([*key, v, orig, split, round(100*(split/orig-1), 3),
                     round(100*(split/v-1), 3)])
