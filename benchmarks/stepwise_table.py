"""
Markdown table of the memory of the search graph and of the runtime of solve() after each step, on the heaviest
experiments. Runtimes: fastest of the runs of benchmarks/stepwise.py. Memories (MiB, measured with
src/memory_profile.py through benchmarks/memory.py, deterministic): reported below, per step.

Usage: uv run python benchmarks/stepwise_table.py benchmarks/output/stepwise.jsonl
"""
import sys, json
SPECS = [('careval', 'careval (456,452, complete)'), ('nursery', 'nursery (166,044, complete)'), ('tictactoe:150000', 'tictactoe (150,000)'),
         ('balance-f', 'balance-f (676,149, complete)'), ('mushroom:15000', 'mushroom (15,000)'), ('krvskp:20000', 'krvskp (20,000)'),
         ('lymph:30000', 'lymph (30,000)')]
STEPS = ['Bit vectors not stored', 'Compaction', 'Lighter objects, no GC', 'Attribute bitmasks', 'Compact children and queues',
         'Compact class counts', 'Integer identifiers', 'Class counts with numpy']
# Memory of the search graph in MiB, per experiment, after each step (class counts with numpy does not change it).
MEMORY = {'careval': [8304, 6389, 5857, 5175, 3874, 3382, 3143, 3143], 'nursery': [6109, 4975, 4653, 3790, 2906, 2601, 2464, 2464],
          'tictactoe:150000': [5288, 4485, 4129, 3047, 2157, 2047, 1932, 1932], 'balance-f': [4662, 3003, 2729, 2509, 1929, 1676, 1529, 1529],
          'mushroom:15000': [7362, 7338, 7164, 2385, 1771, 1684, 1678, 1678], 'krvskp:20000': [6313, 6235, 6064, 2173, 1500, 1427, 1380, 1380],
          'lymph:30000': [5014, 4934, 4681, 2530, 1862, 1629, 1569, 1569]}
rows = [json.loads(l) for l in open(sys.argv[1])]
best = {}
for r in rows:
    k = (r['spec'], r['step'])
    best[k] = min(best.get(k, float('inf')), r['runtime'])
header = ['Dataset (iterations)']
for i, step in enumerate(STEPS):
    name = step if i == 0 else '+ ' + step
    header += [name + ' (memory)', name + ' (runtime)']
header += ['Total (memory)', 'Total (runtime)']
lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
for spec, label in SPECS:
    cells = [label]
    for i, step in enumerate(STEPS):
        cells += ['%.2f GB' % (MEMORY[spec][i] / 1024), '%.1f s' % best[(spec, step)]]
    cells += ['%+.0f%%' % (100 * (MEMORY[spec][-1] / MEMORY[spec][0] - 1)), '%+.0f%%' % (100 * (best[(spec, STEPS[-1])] / best[(spec, STEPS[0])] - 1))]
    lines.append('| ' + ' | '.join(cells) + ' |')
print('\n'.join(lines))
