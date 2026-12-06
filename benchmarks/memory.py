"""Memory of the search graph (accounted with src/memory_profile.py) and peak RSS of the process, for one experiment."""
import sys, os, io, json, resource, argparse, contextlib
p = argparse.ArgumentParser(); p.add_argument('--src', required=True); p.add_argument('--mode', default=None); p.add_argument('spec')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src')
sys.path.insert(0, SRC); sys.path.insert(0, os.path.abspath(args.src)); os.chdir(SRC)   # args.src first: its modules shadow src's.
import numpy as np
from branches import Branches
from experiments import arguments
from memory_profile import account
name, n = (args.spec.split(':') + ['5000000'])[:2]
a = arguments[name]
data = np.genfromtxt('../data/preprocessed/' + name + '.txt', delimiter=' ', dtype=int)
alg = Branches(data, a['encoding']) if args.mode is None else Branches(data, a['encoding'], bit_vectors=args.mode)
with contextlib.redirect_stdout(io.StringIO()):
    it = alg.solve(a['lambd'], n=int(n), print_iter=10**9, time_limit=10**9)
rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # Bytes on macOS.
acc = account(alg.dict_branches, alg.n_total, alg.lattice)
print(json.dumps(dict(dataset=name, mode=args.mode or 'original', iterations=it, nodes=acc['n_nodes'], total=acc['total'],
                      bv=acc['comp']['bit_vector'], rss=rss)), flush=True)
