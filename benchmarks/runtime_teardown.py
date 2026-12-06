"""Time solve() and the teardown of the search graph (memo cleared, objects freed) separately, for one experiment."""
import sys, os, io, gc, json, argparse, contextlib
from time import perf_counter
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--mode', default='none'); p.add_argument('spec')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, os.path.abspath(args.src)); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches
from experiments import arguments
name, n = (args.spec.split(':') + ['5000000'])[:2]
a = arguments[name]
data = np.genfromtxt('../data/preprocessed/' + name + '.txt', delimiter=' ', dtype=int)
alg = Branches(data, a['encoding'], bit_vectors=args.mode)
gc.collect(); t = perf_counter()
with contextlib.redirect_stdout(io.StringIO()):
    it = alg.solve(a['lambd'], n=int(n), print_iter=10**9, time_limit=10**9)
t_solve = perf_counter() - t
t = perf_counter()
alg.reinitialise(); del alg; gc.collect()
t_teardown = perf_counter() - t
print(json.dumps(dict(dataset=name, iterations=it, solve=t_solve, teardown=t_teardown, total=t_solve + t_teardown)), flush=True)
