"""Validate raw full-generation trials and summarize matched variants.

The control is always the first timed mode in a shape. Different files have
different plan tables. Never use a measurement from another file as a control.
The interval after the last prompt is a tail estimate. Per-request averages
and measured live gaps are reported separately when available.
"""
import argparse
import csv
from collections import defaultdict
import math
from pathlib import Path
from statistics import median
import sys

from model import HERE

METRICS = ('rate', 'ms', 'first50_ms', 'first95_ms', 'first_last_ms',
           'decode_interval_ms', 'tpot50_ms', 'tpot95_ms', 'last50_ms', 'last95_ms',
           'gap50_ms', 'gap95_ms')
KEYS = ('tp', 'pp', 'chunk', 'c', 'prompt', 'output', 'capacity', 'requests',
        'max_prompt', 'max_output', 'period_us', 'workload', 'input_tokens', 'output_tokens')


def read(file):
    with Path(file).open(newline='') as f:
        for row in csv.DictReader(f):
            if None in row or None in row.values():
                raise ValueError(f"{file} contains a partial row")
            yield row


def aggregate(trials, source):
    shapes = defaultdict(lambda: defaultdict(dict))
    controls = {}
    for row in trials:
        shape = tuple(row.get(k, '') for k in KEYS)
        if not set(('rep', 'mode', 'rate', 'ms')) <= row.keys():
            raise ValueError("expected timed generation data")
        mode = row['mode']
        rep = int(row['rep'])
        if rep < 0 or rep in shapes[shape][mode]:
            raise ValueError(f"duplicate or invalid repetition {rep} for {mode} in {source}")
        if shape not in controls:
            if rep != 0:
                raise ValueError(f"missing first repetition in {source}")
            controls[shape] = mode
        if row.get('reference', controls[shape]) != controls[shape]:
            raise ValueError(f"reference mismatch in {source}")
        is_live = 'requests' in row
        count = int(row['output_tokens']) if is_live else int(row['c']) * int(row['output'])
        if int(row['tp']) * int(row['pp']) != 4 or count < 1:
            raise ValueError(f"unexpected topology or no outputs in {source}")
        for metric in METRICS:
            if metric not in row:
                continue
            val = float(row[metric])
            if val < 0 or not math.isfinite(val):
                raise ValueError(f"invalid {metric} in {source}")
        # Both fields are independently printed to four decimal places.
        ms = float(row['ms'])
        rate = float(row['rate'])
        if abs(ms * rate - count * 1000) > 0.000051 * (ms + rate + 1):
            raise ValueError(f"throughput disagrees with elapsed time in {source}")
        dt, dr = int(row['diff_tokens']), int(row['diff_requests'])
        if not 0 <= dr <= dt <= count or (dr == 0) != (dt == 0):
            raise ValueError(f"inconsistent output differences in {source}")
        shapes[shape][mode][rep] = row

    for shape, modes in shapes.items():
        control = controls[shape]
        baseline = modes[control]
        expected = set(range(len(baseline)))
        if expected != baseline.keys() or any(v.keys() != expected for v in modes.values()):
            raise ValueError(f"missing repetitions for {source} {shape}")
        if int(baseline[0]['diff_tokens']):
            raise ValueError(f"first timed trial is not the reference in {source}")
        reference_rate = median(float(b['rate']) for b in baseline.values())
        for name, by_rep in modes.items():
            rows = list(by_rep.values())
            first = rows[0]
            for row in rows:
                if 'hash' in row and (row['hash'] == baseline[0]['hash']) != (int(row['diff_tokens']) == 0):
                    raise ValueError(f"hash mismatch in {source}")
                if 'repeat_diff' in row and int(row['repeat_diff']) != int(row['hash'] != first['hash']):
                    raise ValueError(f"repeat hash mismatch in {source}")
            rates = [float(row['rate']) for row in rows]
            matched = [float(by_rep[i]['rate']) / float(baseline[i]['rate']) for i in expected]
            result = dict(source=source, **dict(zip(KEYS, shape)))
            if not result['output_tokens']:
                result['output_tokens'] = int(first['output']) * int(first['c'])
            result.update(kind='live' if 'requests' in first else
                          ('profile' if int(first['start_ns']) else 'burst'),
                          reference=control, mode=name, reps=len(rows))
            for k in METRICS:
                result[k] = median(float(x[k]) for x in rows) if k in first else ''
            result.update(min_rate=min(rates), max_rate=max(rates),
                          rate_ratio=median(rates)/reference_rate,
                          min_paired_ratio=min(matched), max_paired_ratio=max(matched))
            for k in ('diff_tokens', 'diff_requests', 'diff_first', 'repeat_diff', 'fixed_diff', 'fixed_requests'):
                result['max_' + k] = max((int(x[k]) for x in rows if x.get(k)), default='')
            yield {k: round(v, 6) if isinstance(v, float) else v for k, v in result.items()}


def gather(files):
    for path in sorted(files):
        records = list(read(path))
        if not records:
            raise ValueError(f"no records in {path}")
        if 'mode' in records[0] and 'rate' in records[0]:
            yield from aggregate(records, path.stem)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('files', type=Path, nargs='*')
    args = parser.parse_args()
    rows = list(gather(args.files or (HERE / 'data').glob('*.csv')))
    if not rows:
        parser.error('no timed measurements')
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
