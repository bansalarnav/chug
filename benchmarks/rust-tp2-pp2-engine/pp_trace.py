"""Summarize CHUG_PP_TRACE=1 stderr. Compare only timestamps on the same GPU."""
import csv
import sys
from collections import defaultdict


def summarize(lines):
    steps = defaultdict(dict)
    for line in lines:
        if line.startswith("pp_trace,"):
            _, gpu, step, rows, label, ms = line.strip().split(",")
            steps[int(gpu), int(step), int(rows)][label] = float(ms)

    compute = defaultdict(list)
    for (gpu, _, _), times in steps.items():
        compute[gpu].append((times["compute_start"], times["compute_end"]))

    groups = defaultdict(list)
    for (gpu, _, rows), times in steps.items():
        start, end = times["copy_start"], times["copy_end"]
        hidden = sum(max(0, min(end, b) - max(start, a)) for a, b in compute[gpu])
        groups[gpu, rows].append(
            (times["compute_end"] - times["compute_start"], end - start, hidden)
        )

    for (gpu, rows), spans in sorted(groups.items()):
        compute_ms, copy_ms, hidden_ms = map(sum, zip(*spans))
        n = len(spans)
        yield (gpu, rows, n, round(compute_ms / n, 4), round(copy_ms / n, 4),
               round(100 * hidden_ms / copy_ms, 2) if copy_ms else 0)


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("gpu", "rows", "copies", "mean_compute_ms", "mean_copy_ms", "overlap_pct"))
    writer.writerows(summarize(sys.stdin))
