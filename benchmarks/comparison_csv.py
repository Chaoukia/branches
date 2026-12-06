"""
results/memory_efficiency_comparison.csv from the output of benchmarks/compare_full.py.

The records of a later rerun (--rerun, e.g. a rerun of some experiments with a different memory limit) replace those
of the same experiment and implementation. For the runs stopped by the memory limit, the solution columns hold the best
tree found when the search was stopped, and Runtime is the time until it was stopped.

Usage: uv run python benchmarks/comparison_csv.py results.jsonl [--rerun rerun.jsonl] [--out results/memory_efficiency_comparison.csv]
"""
import re, json, argparse
import pandas as pd
p = argparse.ArgumentParser(); p.add_argument('results'); p.add_argument('--rerun', default=None)
p.add_argument('--out', default='results/memory_efficiency_comparison.csv')
args = p.parse_args()
rows = {(r['name'], r['version']): r for r in map(json.loads, open(args.results))}
if args.rerun:
    rows.update({(r['name'], r['version']): r for r in map(json.loads, open(args.rerun))})


def status(r):
    if r['status'] in ('completed', 'timeout'):
        return {'completed': 'completed', 'timeout': 'time limit'}[r['status']]
    return 'memory limit (%s GB)' % re.search(r'\((\d+(?:\.\d+)?) GB\)', r['status']).group(1)


df = pd.DataFrame([{
    'Experiment': r['name'], 'Implementation': r['version'], 'Status': status(r),
    'Iterations': r.get('iterations', r.get('last_iteration_printed')),
    'Runtime': round(r['runtime'], 3) if 'runtime' in r else None,
    'Time to memory limit': round(r['wall'], 1) if 'runtime' not in r else None,
    'Peak memory (GB)': round(r['peak_gb'], 3),
    'Objective': r.get('objective'), 'Accuracy': r.get('accuracy'), 'Splits': r.get('splits'),
    'Leaves': r.get('leaves'), 'Depth': r.get('depth')} for r in rows.values()])
if df['Time to memory limit'].isna().all():
    df = df.drop(columns='Time to memory limit')   # All the stopped runs report their runtime.
for c in ['Iterations', 'Splits', 'Leaves', 'Depth']:
    df[c] = df[c].astype('Int64')
df.to_csv(args.out, index=False)
print(df.shape, df['Status'].value_counts().to_dict())
