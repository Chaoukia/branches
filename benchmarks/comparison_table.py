"""
Markdown tables of results/memory_efficiency_comparison.csv, original vs current implementation on all the experiments:\nefficiency (iterations, runtime, peak memory) and solutions (objective, accuracy, number of splits). In the solutions\ntable, the objective of the current implementation is in bold where it is better than that of the original one.
A dagger marks a run stopped by the memory limit: its iterations are those reached, its runtime the time until it was
stopped, and its objective that of the best tree found by then (as when the time limit is reached).

Usage: uv run python benchmarks/comparison_table.py [results/memory_efficiency_comparison.csv]
"""
import sys
import pandas as pd
df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else 'results/memory_efficiency_comparison.csv')
stopped = lambda r: r['Status'] != 'completed'
mark = lambda r, text: text + (' †' if stopped(r) else '')
efficiency = {
    'Iterations': lambda r: mark(r, '{:,}'.format(int(r['Iterations']))),
    'Runtime': lambda r: mark(r, '%.3f s' % r['Runtime'] if r['Runtime'] < 1 else '%.1f s' % r['Runtime']) if pd.notna(r['Runtime']) else mark(r, '%.1f s' % r['Time to memory limit']),
    'Peak memory': lambda r: '%.2f GB' % r['Peak memory (GB)'],
}
solution = {
    'Objective': lambda r: mark(r, '%.4f' % r['Objective']) if pd.notna(r['Objective']) else '-',
    'Accuracy': lambda r: mark(r, '%.4f' % r['Accuracy']) if pd.notna(r['Accuracy']) else '-',
    'Splits': lambda r: mark(r, '%d' % r['Splits']) if pd.notna(r['Splits']) else '-',
}


def table(cells):
    header = ['Dataset'] + ['%s (%s)' % (c, v) for c in cells for v in ('original', 'current')]
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for name, g in df.groupby('Experiment', sort=False):
        o, c = g[g['Implementation'] == 'original'].iloc[0], g[g['Implementation'] == 'current'].iloc[0]
        if not stopped(o) and not stopped(c):   # Same solution when both implementations terminate.
            assert (o['Objective'], o['Accuracy'], o['Splits']) == (c['Objective'], c['Accuracy'], c['Splits']), name
        row = [name]
        for col, f in cells.items():
            co = f(c)
            if col == 'Objective' and pd.notna(o['Objective']) and pd.notna(c['Objective']) and c['Objective'] > o['Objective']:
                value, _, dagger = co.partition(' ')
                co = '**%s**' % value + (' ' + dagger if dagger else '')   # Better solution than the original implementation.
            row += [f(o), co]
        lines.append('| ' + ' | '.join(row) + ' |')
    return '\n'.join(lines)


print(table(efficiency) + '\n\n' + table(solution))
