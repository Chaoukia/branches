"""Run one experiment exactly as experiments.py does (n=5000000, time_limit=300), printing the progress lines of solve()
and, at the end, a JSON line with the result and the peak RSS of the process."""
import sys, os, json, argparse, resource
from time import time
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--name', required=True)
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, os.path.abspath(args.src)); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches
from experiments import arguments
assert os.path.abspath(sys.modules['branches'].__file__).startswith(os.path.abspath(args.src))
a = arguments[args.name]
data = np.genfromtxt('../data/preprocessed/' + args.name + '.txt', delimiter=' ', dtype=int)
alg = Branches(data, a['encoding'])
start = time()
iterations = alg.solve(a['lambd'], n=5000000, print_iter=a['print_iter'], time_limit=300)   # Progress lines: 'Iteration N'.
runtime = time() - start
branches, splits = alg.lattice.infer()
depth = max(b.depth for b in branches)
acc = float(((alg.predict(data[:, :-1]) == data[:, -1]).sum()) / alg.n_total)
print(json.dumps(dict(name=args.name, completed=bool(alg.lattice.root.complete), iterations=iterations, runtime=runtime,
                      objective=acc - a['lambd'] * splits, accuracy=acc, splits=splits, leaves=len(branches), depth=depth,
                      nodes=len(alg.dict_branches), max_rss_gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**3)), flush=True)
