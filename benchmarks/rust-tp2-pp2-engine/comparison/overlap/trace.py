"""Intersect the two lanes' GPU-event intervals within each GPU clock."""
import csv
from collections import defaultdict
import sys

events = defaultdict(dict)
for line in sys.stdin:
    if line.startswith("lane_trace,"):
        _, gpu, lane, step, rows, label, ms = line.strip().split(",")
        events[int(gpu), lane, int(step)][label] = float(ms)

lanes = defaultdict(lambda: defaultdict(list))
for (gpu, lane, step), marks in events.items():
    phase = "prefill" if "prefill_start" in marks else "decode"
    start = marks[phase + "_start"]
    end = marks["compute_end"]
    assert end >= start
    lanes[gpu][lane].append((start, end, phase))

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["gpu", "prefill_prefill_ms", "prefill_decode_ms", "decode_decode_ms",
                 "active_union_ms", "overlap_pct"])
for gpu, streams in sorted(lanes.items()):
    a, b = streams.values()
    intersections = [0.0] * 3
    for start, end, phase in a:
        for other_start, other_end, other_phase in b:
            index = (phase == "decode") + (other_phase == "decode")
            intersections[index] += max(0, min(end, other_end) - max(start, other_start))
    total = sum(end - start for start, end, _ in a+b) - sum(intersections)
    writer.writerow([gpu, *(round(t, 3) for t in intersections), round(total, 3),
                     round(100 * sum(intersections) / total, 2)])
