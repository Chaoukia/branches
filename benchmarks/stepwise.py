"""
Runtime of solve() after each step of the memory-efficiency work, on the heaviest experiments.

Each step is a commit; its sources are extracted from git. For every pass, every experiment and every step, solve() is
timed in a separate process (benchmarks/runtime.py, bit_vectors='none'); the steps alternate within each experiment so
that slow drifts of the machine affect them alike. Results: one JSON line per run in --out.

Usage: uv run python benchmarks/stepwise.py --out benchmarks/output/stepwise.jsonl [--passes 2]
"""
import os, sys, json, time, argparse, subprocess
STEPS = [('Bit vectors not stored', 'd7358eb'), ('Compaction', 'd1e6984'), ('Lighter objects, no GC', 'bec5dda'),
         ('Attribute bitmasks', 'd79aa4d'), ('Compact children and queues', 'df06cc2'), ('Compact class counts', '0250543'),
         ('Integer identifiers', '224df0a'), ('Class counts with numpy', '2891203')]
SPECS = ['careval', 'nursery', 'tictactoe:150000', 'balance-f', 'mushroom:15000', 'krvskp:20000', 'lymph:30000']
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--passes', type=int, default=2)
args = p.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(B)
sources = os.path.join(os.path.dirname(os.path.abspath(args.out)), 'sources')
for _, commit in STEPS:
    d = os.path.join(sources, commit); os.makedirs(d, exist_ok=True)
    for f in subprocess.run(['git', '-C', R, 'ls-tree', '--name-only', commit, 'src/'], capture_output=True, text=True).stdout.split():
        if f.endswith('.py'):
            open(os.path.join(d, os.path.basename(f)), 'w').write(subprocess.run(['git', '-C', R, 'show', commit + ':' + f], capture_output=True, text=True).stdout)
todo = [(p_, spec, step, commit) for p_ in range(args.passes) for spec in SPECS for step, commit in STEPS]
total, t0, durations = len(todo), time.time(), {}


def fmt(seconds):
    h, rest = divmod(int(seconds), 3600)
    m, s_ = divmod(rest, 60)
    return '%dh%02dm%02ds' % (h, m, s_) if h else '%dm%02ds' % (m, s_)


def progress(done, current):
    """Progress bar, redrawn in place. ETA: first-pass duration of each remaining run when known, else the mean so far."""
    elapsed = time.time() - t0
    mean = elapsed / done if done else None
    eta = fmt(sum(durations.get((spec, step), mean) for _, spec, step, _ in todo[done:])) if done else '?'
    width = 40
    filled = int(width * done / total)
    sys.stdout.write('\r\033[K[%s%s] %3d/%d (%3.0f%%) | elapsed %s | ETA %s | %s' % (
        '#' * filled, '.' * (width - filled), done, total, 100 * done / total, fmt(elapsed), eta, current))
    sys.stdout.flush()


print('Runtime of solve() after each of the %d steps, on %d experiments, %d passes: %d runs.\n' % (len(STEPS), len(SPECS), args.passes, total))
with open(args.out, 'a') as out:
    for done, (p_, spec, step, commit) in enumerate(todo):
        progress(done, 'running: pass %d, %s, %s' % (p_ + 1, spec, step))
        start = time.time()
        res = subprocess.run(['uv', 'run', '--project', R, 'python', os.path.join(B, 'runtime.py'), '--k', '1', '--mode', 'none',
                              '--src', os.path.join(sources, commit), spec], capture_output=True, text=True, check=True)
        durations.setdefault((spec, step), time.time() - start)
        r = json.loads(res.stdout.strip().splitlines()[-1])
        r.update(step=step, commit=commit, spec=spec, run=p_)
        out.write(json.dumps(r) + '\n'); out.flush()
        sys.stdout.write('\r\033[Kpass %d  %-17s %-28s solve %8.2fs  (%d iterations)\n' % (p_ + 1, spec, step, r['runtime'], r['iterations']))
    progress(total, 'done')
print('\n\nFinished in %s. Results: %s' % (fmt(time.time() - t0), args.out))
