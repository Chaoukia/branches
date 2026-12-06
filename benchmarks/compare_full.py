"""
Full comparison of the original implementation and the current one on all the experiments of src/experiments.py.

Each experiment runs exactly as in experiments.py (time limit of 300 s), in its own process, once with the original
implementation (extracted from git) and once with the working tree. The parent process samples the physical footprint
of each process every second (macOS: compressed memory included) to record its peak memory, and stops a run that
exceeds the memory limit, so that the original implementation does not drive the machine into swapping.

With --graceful, a run reaching the memory limit is not killed: the search is stopped, as at the time limit, and the
best Decision Tree found so far is reported (see run_experiment.py); the parent only kills a run exceeding the limit by
2 GB, as a safety net. A progress bar shows the runs done, the elapsed time and an ETA (using the durations of a
previous run of the comparison if --eta_from is given).

Usage: uv run python benchmarks/compare_full.py --out results.jsonl [--limit_gb 16] [--graceful] [--eta_from old.jsonl] [names...]
"""
import os, re, sys, json, time, ctypes, ctypes.util, subprocess, argparse
p = argparse.ArgumentParser(); p.add_argument('--out', required=True); p.add_argument('--limit_gb', type=float, default=16)
p.add_argument('--original_ref', default='a700002'); p.add_argument('--graceful', action='store_true')
p.add_argument('--eta_from', default=None); p.add_argument('names', nargs='*')
args = p.parse_args()
B = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(B)
sys.path.insert(0, os.path.join(R, 'src'))
from experiments import arguments

# Original sources, extracted from git next to the results.
ORIG = os.path.join(os.path.dirname(os.path.abspath(args.out)), 'sources', args.original_ref)
os.makedirs(ORIG, exist_ok=True)
for f in subprocess.run(['git', '-C', R, 'ls-tree', '--name-only', args.original_ref, 'src/'], capture_output=True, text=True).stdout.split():
    if f.endswith('.py'):
        open(os.path.join(ORIG, os.path.basename(f)), 'w').write(subprocess.run(['git', '-C', R, 'show', args.original_ref + ':' + f], capture_output=True, text=True).stdout)

libproc = ctypes.CDLL(ctypes.util.find_library('proc') or '/usr/lib/libproc.dylib')

def footprint(pid):
    buf = (ctypes.c_uint64 * 64)()
    if libproc.proc_pid_rusage(pid, 2, ctypes.byref(buf)) != 0:
        return None
    return int(buf[2 + 7])    # rusage_info_v2.ri_phys_footprint

def python_child(proc):
    """uv run spawns the python interpreter as a child process: find its pid."""
    out = subprocess.run(['pgrep', '-P', str(proc.pid)], capture_output=True, text=True).stdout.split()
    return int(out[0]) if out else None

limit = (args.limit_gb + (2 if args.graceful else 0)) * 1024**3   # Hard kill: at the limit, or 2 GB above it as a safety net.
todo = [(name, version, src) for name in (args.names or list(arguments)) for version, src in [('original', ORIG), ('current', os.path.join(R, 'src'))]]
previous = {}
if args.eta_from:
    for l in open(args.eta_from):
        r = json.loads(l); previous[(r['name'], r['version'])] = r['wall']
t_start = time.time()


def fmt(seconds):
    m, s_ = divmod(int(seconds), 60)
    return '%dm%02ds' % (m, s_)


def progress(done, current):
    elapsed = time.time() - t_start
    mean = elapsed / done if done else 60
    remaining = sum(previous.get((n, v), mean) for n, v, _ in todo[done:])
    width = 40; filled = int(width * done / len(todo))
    sys.stdout.write('\r\033[K[%s%s] %2d/%d (%3.0f%%) | elapsed %s | ETA %s | %s' % ('#' * filled, '.' * (width - filled), done, len(todo),
                     100 * done / len(todo), fmt(elapsed), fmt(remaining) if (done or previous) else '?', current))
    sys.stdout.flush()


print('%d runs, memory limit %g GB (%s).\n' % (len(todo), args.limit_gb, 'search stopped and best tree reported' if args.graceful else 'run killed'))
with open(args.out, 'a') as f:
    for done, (name, version, src) in enumerate(todo):
        if True:
            progress(done, 'running: %s, %s' % (name, version))
            cmd = ['uv', 'run', '--project', R, 'python', '-u', os.path.join(B, 'run_experiment.py'), '--src', src, '--name', name]
            if args.graceful:
                cmd += ['--memory_limit_gb', str(args.limit_gb)]
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            peak, pid, killed, t0 = 0, None, False, time.time()
            while proc.poll() is None:
                pid = pid or python_child(proc)
                fp = footprint(pid) if pid else None
                if fp:
                    peak = max(peak, fp)
                    if fp > limit:
                        subprocess.run(['kill', '-9', str(pid)]); killed = True
                time.sleep(1)
            out, err = proc.communicate()
            res = dict(name=name, version=version, peak_gb=peak / 1024**3, wall=time.time() - t0)
            printed = re.findall(r'^Iteration (\d+)', out, flags=re.M)
            res['last_iteration_printed'] = int(printed[-1]) if printed else 0
            if killed:
                res['status'] = 'memory limit (%g GB) exceeded' % args.limit_gb
            elif proc.returncode != 0:
                res.update(status='error', error=err[-1000:])
            else:
                res.update(json.loads(out.strip().splitlines()[-1]))
                if res.get('stopped_by_memory'):
                    res['status'] = 'memory limit (%g GB) reached, search stopped' % args.limit_gb
                else:
                    res['status'] = 'completed' if res['completed'] else 'timeout'
                res['peak_gb'] = max(res['peak_gb'], res['max_rss_gb'], res.get('footprint_gb') or 0)   # Short runs end before the first sample.
            f.write(json.dumps(res) + '\n'); f.flush()
            sys.stdout.write('\r\033[K%-12s %-8s %-48s peak %6.2f GB  wall %5.0fs  objective %s\n' % (
                name, version, res['status'], res['peak_gb'], res['wall'], '%.4f' % res['objective'] if 'objective' in res else '-'))
    progress(len(todo), 'done')
    print('\n\nFinished in %s. Results: %s' % (fmt(time.time() - t_start), args.out))
