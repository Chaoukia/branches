"""
Run one experiment exactly as experiments.py does (n=5000000, time_limit=300, unless --n is given), printing the
progress lines of solve() and, at the end, a JSON line with the result and the peak RSS of the process.

With --memory_limit_gb, the search is stopped once the physical footprint of the process exceeds the limit (checked
every 100 iterations, between two iterations, so that the search graph is intact), and the best Decision Tree found so
far is returned, as when the time limit is reached. This works with any implementation, original or current, by
wrapping the select() method of the lattice, called once at the start of every iteration.
"""
import sys, os, json, argparse, resource
from time import time
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--name', required=True)
p.add_argument('--n', type=int, default=5000000, help='Maximum number of iterations (as experiments.py by default).')
p.add_argument('--memory_limit_gb', type=float, default=None, help='Stop the search, as at the time limit, above this physical footprint.')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, args.src); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches
from experiments import arguments
assert os.path.abspath(sys.modules['branches'].__file__).startswith(args.src)
a = arguments[args.name]
data = np.genfromtxt('../data/preprocessed/' + args.name + '.txt', delimiter=' ', dtype=int)
alg = Branches(data, a['encoding'])


class MemoryLimit(Exception):
    pass


import ctypes, ctypes.util
libproc = ctypes.CDLL(ctypes.util.find_library('proc') or '/usr/lib/libproc.dylib') if sys.platform == 'darwin' else None
rusage = (ctypes.c_uint64 * 64)()


def footprint():
    """Physical footprint of this process (macOS), compressed memory included; None elsewhere."""
    if libproc is None or libproc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(rusage)) != 0:
        return None
    return rusage[2 + 7]    # rusage_info_v2.ri_phys_footprint


selects = [0]
if args.memory_limit_gb:
    limit, select = args.memory_limit_gb * 1024**3, alg.lattice.select

    def select_checked():
        selects[0] += 1
        if selects[0] % 100 == 0 and footprint() > limit:
            raise MemoryLimit   # Before the iteration starts: the search graph is intact.
        return select()

    alg.lattice.select = select_checked

start = time()
stopped = False
try:
    iterations = alg.solve(a['lambd'], n=args.n, print_iter=a['print_iter'], time_limit=300)   # Progress lines: 'Iteration N'.
except MemoryLimit:
    stopped, iterations = True, selects[0] - 1    # Iterations completed before the stop.
runtime = time() - start
branches, splits = alg.lattice.infer()
depth = max(b.depth for b in branches)
acc = float(((alg.predict(data[:, :-1]) == data[:, -1]).sum()) / alg.n_total)
print(json.dumps(dict(name=args.name, completed=bool(alg.lattice.root.complete), stopped_by_memory=stopped, iterations=iterations,
                      runtime=runtime, objective=acc - a['lambd'] * splits, accuracy=acc, splits=splits, leaves=len(branches),
                      depth=depth, nodes=len(alg.dict_branches), max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3,
                      footprint_gb=(footprint() or 0) / 1024**3)), flush=True)   # Footprint at the end: the search graph is still in memory.
os._exit(0)   # Skip the teardown of a search graph of up to tens of GB.
