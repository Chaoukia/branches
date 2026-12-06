"""Summarise a validation run of benchmarks/validate.sh: identity, memory and runtime vs the baseline commit."""
import os, sys, json
OUT = os.environ.get('BENCH_OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'output'))
TAG = sys.argv[1]
load = lambda f: [json.loads(l) for l in open(os.path.join(OUT, TAG + '_' + f + '.jsonl'))]
o, n, p = load('id_orig'), load('id_none'), load('id_packed')
bad = [(a['dataset'], [k for k in a if not (a[k] == b[k] == c[k])]) for a, b, c in zip(o, n, p) if not (a == b == c)]
print('IDENTITY: %d datasets, %s' % (len(o), 'original = none = packed on all' if not bad and len(o) == len(n) == len(p) == 32 else 'DIFFERENCES %s' % bad))
base = load('id_base')
diff_base = [a['dataset'] for a, b in zip(base, n) if a != b]
print('IDENTITY vs baseline commit: %s' % ('identical on all %d' % len(base) if not diff_base and len(base) == len(n) else 'DIFFERENCES %s' % diff_base))
G = 1024**2; by = {}
for r in load('mem'): by.setdefault(r['dataset'], {})[r['mode']] = r
print('\nMEMORY (baseline -> new)')
print('%-10s %8s %9s | %21s | %21s | %6s %6s' % ('dataset', 'iters', 'nodes', 'baseline memo / RSS', 'new memo / RSS', 'memo', 'RSS'))
for d, m in by.items():
    b, c = m['baseline'], m['new']
    assert b['nodes'] == c['nodes'] and b['iterations'] == c['iterations'], d
    print('%-10s %8d %9d | %8.0fMB / %7.0fMB | %8.0fMB / %7.0fMB | %5.1f%% %5.1f%%' % (d, b['iterations'], b['nodes'], b['total']/G, b['rss']/G, c['total']/G, c['rss']/G, 100*(1-c['total']/b['total']), 100*(1-c['rss']/b['rss'])))
print('\nRUNTIME, best of 3 (baseline -> new)')
for a, b in zip(load('rt_head'), load('rt_new')):
    assert a['iterations'] == b['iterations']
    print('%-12s %8d | %7.3fs -> %7.3fs | x%.3f' % (a['dataset'], a['iterations'], a['runtime'], b['runtime'], b['runtime'] / a['runtime']))
print('\nRUNTIME, large full runs, interleaved (solve / teardown / total)')
rows = load('rti')
for d in ['careval', 'nursery']:
    for v in ['head', 'new']:
        rs = [r for r in rows if r['dataset'] == d and r['version'] == v]
        print('%-8s %-4s %s' % (d, v, ' | '.join('%.2fs / %.2fs / %.2fs' % (r['solve'], r['teardown'], r['total']) for r in rs)))
    h = [r['total'] for r in rows if r['dataset'] == d and r['version'] == 'head']; nn = [r['total'] for r in rows if r['dataset'] == d and r['version'] == 'new']
    print('%-8s total ratio (min vs min) x%.3f' % (d, min(nn) / min(h)))
