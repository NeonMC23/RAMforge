#!/usr/bin/env python3
"""Static frequency top-k cache bound from an MCT1 routing trace."""
import collections, sys
from pathlib import Path
# Load the trace reader without executing analyze_trace.py's CLI main.
src = Path(__file__).with_name('analyze_trace.py')
ns = {}
exec(src.read_text().split('def main():')[0], ns)
trace = Path(sys.argv[1]) if len(sys.argv) > 1 else ns['TRACE']
n_layer, n_used, groups, records = ns['read_trace'](trace)
g = groups[0]
layers = g['layers']
n_expert = g['n_expert']
freq = collections.Counter()
for il, nu, ids in records:
    for e in set(ids):
        freq[(il, e)] += 1
total_occ = sum(freq.values())
print(f'total unique layer-expert keys {len(freq)} of {len(layers) * n_expert}')
for slots in (253, 281):
    top = freq.most_common(slots)
    selected = {key for key, _ in top}
    misses = len(selected) + sum(
        1
        for il, nu, ids in records
        for e in set(ids)
        if (il, e) not in selected
    )
    hits = total_occ - misses
    print(
        f'static top-k slots={slots}: occurrences={total_occ} hits={hits} '
        f'misses={misses} hit_rate={hits / total_occ * 100:.2f}%'
    )
print('native ClassLRU slots=253 hits=10807 misses=26962 (trace_summary/policy_sim2 exact)')
