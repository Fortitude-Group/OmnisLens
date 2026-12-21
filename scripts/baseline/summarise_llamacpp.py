"""Turn results/baseline/llamacpp-*.json into the markdown tables for measurements/m2-llamacpp.md.
Usage: python -I summarise_llamacpp.py <results/baseline dir>"""
import json, os, sys, glob

BW = {'3080ti': 912e9}  # GB/s ceiling, RTX 3080 Ti spec sheet
d = sys.argv[1]
rows = []
for f in sorted(glob.glob(os.path.join(d, 'llamacpp-*.json'))):
    name = os.path.basename(f)[len('llamacpp-'):-5]
    try:
        data = json.load(open(f))
    except Exception as e:
        err = open(f + '.err', errors='replace').read().strip().splitlines()
        rows.append((name, None, f'no JSON ({e.__class__.__name__}); stderr tail: ' + ' | '.join(err[-2:])[:300]))
        continue
    rows.append((name, data, None))
print('| run (gpu-backend-build-model) | quant | model bytes | pp512 d0 | pp512 d512 | pp512 d2048 | tg128 d0 | tg128 d512 | tg128 d2048 | tg128 d0 as % of 912 GB/s |')
print('|---|---|---:|---:|---:|---:|---:|---:|---:|---:|')
fails = []
for name, data, err in rows:
    if data is None:
        fails.append((name, err)); continue
    cell = {}
    for e in data:
        k = ('pp' if e['n_gen'] == 0 else 'tg', e.get('n_depth', 0))
        cell[k] = (e['avg_ts'], e['stddev_ts'])
    g = lambda kind, dep: f"{cell[(kind, dep)][0]:.1f} +- {cell[(kind, dep)][1]:.1f}" if (kind, dep) in cell else 'n/a'
    e0 = data[0]
    pct = ''
    if ('tg', 0) in cell and name.startswith('3080ti'):
        pct = f"{cell[('tg', 0)][0] * e0['model_size'] / BW['3080ti'] * 100:.0f}%"
    print(f"| {name} | {e0['model_type']} | {e0['model_size']:,} | {g('pp',0)} | {g('pp',512)} | {g('pp',2048)} | {g('tg',0)} | {g('tg',512)} | {g('tg',2048)} | {pct} |")
if fails:
    print('\nFailed or empty runs:\n')
    for n, e in fails: print(f'- `{n}`: {e}')
