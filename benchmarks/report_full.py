"""Report of benchmarks/compare_full.py: validity of the current implementation and its memory and runtime gains."""
import sys, json, math
rows = [json.loads(l) for l in open(sys.argv[1])]
by = {}
for r in rows:
    by.setdefault(r['name'], {})[r['version']] = r
short = lambda r: {'completed': 'done', 'timeout': 'timeout'}.get(r['status'], '16GB cap' if 'memory' in r['status'] else r['status'])
iters = lambda r: r['iterations'] if 'iterations' in r else r.get('last_iteration_printed', 0)
gm = lambda xs: math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float('nan')

print('%-12s | %-8s %-8s | %-8s | %8s %8s %6s | %6s %6s %6s | %9s %9s | %s' % (
    'experiment', 'original', 'current', 'solution', 't orig', 't curr', 'ratio', 'GB or', 'GB cu', 'ratio', 'it orig', 'it curr', 'objective orig -> curr'))
n_both, n_match, rt, mem = 0, 0, [], []
capped = []
for name, v in by.items():
    o, c = v['original'], v['current']
    both = o['status'] == c['status'] == 'completed'
    check = '-'
    if both:
        n_both += 1
        same = all(o[k] == c[k] for k in ['objective', 'accuracy', 'splits', 'leaves', 'depth', 'iterations'])
        n_match += same
        check = 'MATCH' if same else 'MISMATCH'
        if o['runtime'] >= 0.05:
            rt.append(c['runtime'] / o['runtime'])
        mem.append(c['peak_gb'] / o['peak_gb'])
    else:
        capped.append((name, o, c))
    t = lambda r: ('%7.1fs' % r['runtime']) if 'runtime' in r else ('%6.0fs*' % r['wall'])
    tr = lambda r: r.get('runtime', r['wall'])
    obj = lambda r: '%.4f' % r['objective'] if 'objective' in r else 'n/a'
    print('%-12s | %-8s %-8s | %-8s | %8s %8s %5.2fx | %6.2f %6.2f %5.2fx | %9d %9d | %s -> %s' % (
        name, short(o), short(c), check, t(o), t(c), tr(c) / tr(o), o['peak_gb'], c['peak_gb'], c['peak_gb'] / o['peak_gb'], iters(o), iters(c), obj(o), obj(c)))
print('\n* time until the run was stopped by the 16 GB memory cap; iterations of stopped runs are the last progress line printed.')
print('\nVALIDITY: %d experiments completed with both implementations, %d with exactly the same solution (objective, accuracy, splits, leaves, depth) and the same iterations.' % (n_both, n_match))
print('On these: runtime ratio current/original (runs >= 0.05 s): geometric mean %.2fx, range %.2fx-%.2fx; peak memory ratio: geometric mean %.2fx, range %.2fx-%.2fx.' % (
    gm(rt), min(rt), max(rt), gm(mem), min(mem), max(mem)))
print('\nNOT COMPLETED BY BOTH (search explored within the limits, iterations per GB of peak memory):')
for name, o, c in capped:
    print('   %-12s original: %-8s %9d iterations, %5.1f GB -> %8.0f it/GB | current: %-8s %9d iterations, %5.1f GB -> %8.0f it/GB | x%.1f iterations per GB' % (
        name, short(o), iters(o), o['peak_gb'], iters(o) / o['peak_gb'], short(c), iters(c), c['peak_gb'], iters(c) / c['peak_gb'], (iters(c) / c['peak_gb']) / max(iters(o) / o['peak_gb'], 1e-9)))
