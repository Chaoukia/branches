"""Best-of-k runtime of solve() for a given source directory and bit vector option."""
import sys, os, io, gc, json, argparse, contextlib
from time import perf_counter
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--mode', default=None); p.add_argument('--k', type=int, default=3); p.add_argument('specs', nargs='+')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, os.path.abspath(args.src)); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches
from experiments import arguments
for spec in args.specs:
    name, n = (spec.split(':') + ['5000000'])[:2]
    a = arguments[name]
    data = np.genfromtxt('../data/preprocessed/' + name + '.txt', delimiter=' ', dtype=int)
    times = []
    for _ in range(args.k):
        alg = Branches(data, a['encoding']) if args.mode is None else Branches(data, a['encoding'], bit_vectors=args.mode)
        gc.collect(); t = perf_counter()
        with contextlib.redirect_stdout(io.StringIO()):
            it = alg.solve(a['lambd'], n=int(n), print_iter=10**9, time_limit=10**9)
        times.append(perf_counter() - t)
        alg.reinitialise(); del alg; gc.collect()
    print(json.dumps(dict(dataset=name, iterations=it, runtime=min(times))), flush=True)
