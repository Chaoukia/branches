"""
Fingerprint of the result and of the whole final search graph of Branches, for a given source directory.

For each experiment spec (name or name:iterations), prints one JSON line with the iterations, the solution (splits,
leaves, accuracy, objective, tree) and a hash of every node of the final search graph (id, values, status, best
attribute, prediction). Two implementations explore the same search if their lines are equal.
Ids are put in a canonical form so that implementations with different id formats can be compared.
"""
import sys, os, io, re, json, hashlib, argparse, contextlib, gc
p = argparse.ArgumentParser()
p.add_argument('--src', required=True, help='Directory of the Branches sources to test.')
p.add_argument('--mode', default=None, help="bit_vectors option ('none' or 'packed'); omit for the original implementation.")
p.add_argument('--no_children', action='store_true', help='Leave out whether each node has children (compaction clears them).')
p.add_argument('specs', nargs='+')
args = p.parse_args()
args.src = os.path.abspath(args.src)   # Before changing directory.
sys.path.insert(0, os.path.abspath(args.src)); os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
from branches import Branches
from experiments import arguments
assert os.path.abspath(sys.modules['branches'].__file__).startswith(os.path.abspath(args.src))


def literals(key, lattice):
    """Canonical form of a branch id: the sorted tuple of its literals (attribute, value)."""
    if isinstance(key, str):
        key = re.sub(r'np\.int64\((\d+)\)', r'\1', key)
        return tuple(sorted((int(a), int(v)) for a, v in re.findall(r'\((\d+), (\d+)\)', key)))
    return tuple(sorted(lattice.literal_of_bit[b] for b in range(key.bit_length()) if (key >> b) & 1))   # Integer ids.


for spec in args.specs:
    name, n = (spec.split(':') + ['5000000'])[:2]
    a = arguments[name]
    data = np.genfromtxt('../data/preprocessed/' + name + '.txt', delimiter=' ', dtype=int)
    alg = Branches(data, a['encoding']) if args.mode is None else Branches(data, a['encoding'], bit_vectors=args.mode)
    with contextlib.redirect_stdout(io.StringIO()):
        it = alg.solve(a['lambd'], n=int(n), print_iter=10**9, time_limit=10**9)
    branches, splits = alg.lattice.infer()
    acc = float(((alg.predict(data[:, :-1]) == data[:, -1]).sum()) / alg.n_total)
    h = hashlib.sha256()
    for key, b in sorted(((literals(k, alg.lattice), b) for k, b in alg.dict_branches.items()), key=lambda kb: kb[0]):
        h.update(repr((key, float(b.value), float(b.value_greedy), float(b.value_terminal) if b.value_terminal is not None else None,
                       b.complete, b.terminal, None if b.attribute_opt is None else int(b.attribute_opt),
                       None if args.no_children else bool(b.children), int(b.pred))).encode())
    tree = alg.lattice.build_string()
    print(json.dumps(dict(dataset=name, n=int(n), iterations=it, splits=splits, leaves=len(branches), accuracy=repr(acc),
                          objective=repr(acc - a['lambd'] * splits), nodes=len(alg.dict_branches),
                          tree=hashlib.sha256(tree.encode()).hexdigest()[:16], graph=h.hexdigest()[:16])), flush=True)
    alg.reinitialise(); del alg; gc.collect()
