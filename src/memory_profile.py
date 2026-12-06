"""
Memory profiling of the Branches search graph.

Runs Branches on a dataset and, at the end of the run, attributes the memory held by the
memo (dict_branches) to its components (bit vectors, attribute sets, children dicts,
queues, the Branch objects themselves, ...) and to node states (expanded, unexpanded &
complete, unexpanded & incomplete i.e. frontier).

Because Branches never frees anything (every created branch stays in the memo), the
end-of-run snapshot is also the peak of the search graph's memory.

Optionally (--track) it instruments every read of `bit_vector` to establish empirically
when a branch's bit vector is still needed, and (--trace) cross-checks the accounting with tracemalloc.

Usage (from src/):
    uv run python memory_profile.py --datasets monk2-o tictactoe careval-f --time_limit 30 --bit_vectors packed
"""

import sys
import argparse
import tracemalloc
import numpy as np
from time import time

import branch_ordinal
import branch_binary
import branch_binary_multi
from branches import Branches
from experiments import arguments

BRANCH_CLASSES = (branch_ordinal.Branch, branch_binary.BranchBinary, branch_binary_multi.BranchMulti)


# --------------------------------------------------------------------------------------------
# bit_vector access tracking
# --------------------------------------------------------------------------------------------

class Tracker:
    def __init__(self):
        self.iteration = 0
        self.expanding = None      # Branch currently being expanded.
        self.expanded = {}         # id(branch) -> iteration of its expansion (branches have __slots__: no new attributes).
        self.reads = {}            # category -> count
        self.enabled = False

    def record(self, branch):
        if not self.enabled:
            return
        if branch is self.expanding:
            cat = 'own expansion'
        elif id(branch) in self.expanded:
            children = [c for d in branch.children.values() for c in d.values()]
            if children and all(c.children for c in children):
                cat = "other's expansion, owner expanded AND all its children expanded"
            else:
                cat = "other's expansion, owner already expanded"
        else:
            cat = "other's expansion, owner not expanded yet"
        if branch.complete and branch is not self.expanding:
            cat += ' (owner complete)'
        self.reads[cat] = self.reads.get(cat, 0) + 1


TRACKER = Tracker()


SLOT_DESCRIPTORS = {}


def install_tracking(alg):
    # The branch classes have __slots__: wrap the slot descriptor of bit_vector in a property that records the reads.
    for cls in BRANCH_CLASSES:
        slot = cls.__dict__['bit_vector']
        SLOT_DESCRIPTORS[cls] = slot
        cls.bit_vector = property(lambda self, slot=slot: (TRACKER.record(self), slot.__get__(self))[1],
                                  lambda self, value, slot=slot: slot.__set__(self, value))

    lattice = alg.lattice
    select, expand = lattice.select, lattice.expand

    def select_tracked(*args, **kwargs):
        TRACKER.iteration += 1
        return select(*args, **kwargs)

    def expand_tracked(branch, *args, **kwargs):
        TRACKER.expanding = branch
        out = expand(branch, *args, **kwargs)
        TRACKER.expanding = None
        TRACKER.expanded[id(branch)] = TRACKER.iteration
        return out

    lattice.select, lattice.expand = select_tracked, expand_tracked
    TRACKER.enabled = True


def uninstall_tracking():
    TRACKER.enabled = False
    for cls, slot in SLOT_DESCRIPTORS.items():
        cls.bit_vector = slot


# --------------------------------------------------------------------------------------------
# Memory accounting
# --------------------------------------------------------------------------------------------

SCALAR_SIZES = {}


def scalar_size(obj):
    """
    Real allocation of a numpy scalar, calibrated once per type with tracemalloc: sys.getsizeof overstates it
    (32 bytes reported against 24 allocated with numpy 2.x).
    """
    cls = type(obj)
    try:
        return SCALAR_SIZES[cls]
    except KeyError:
        pass
    k = 2000
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    values = np.arange(k).astype(cls)   # Allocated before the measurement starts.
    objs = [None] * k
    start = tracemalloc.get_traced_memory()[0]
    for i in range(k):
        objs[i] = values[i]             # Creates a new scalar object of type cls.
    size = (tracemalloc.get_traced_memory()[0] - start) / k
    if not was_tracing:
        tracemalloc.stop()
    SCALAR_SIZES[cls] = size
    return size


def sizeof(obj, seen):
    """Shallow size of obj, counted only once across the whole graph (shared objects)."""
    if obj is None or id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj, np.generic):
        return scalar_size(obj)
    return sys.getsizeof(obj)


OBJECT_SIZES = {}


def object_size(branch):
    """
    True size of a Branch object, attribute storage included.

    Since Python 3.11 attribute values are stored inline in the object and its __dict__ only exists once it is
    accessed: sys.getsizeof misses the inline values, and reading obj.__dict__ would allocate a dict the solver never
    creates. We therefore calibrate, once per class, the memory of objects carrying the same attributes in the same
    order, with tracemalloc. On Python < 3.11 this equals getsizeof(obj) + getsizeof(obj.__dict__).
    """
    cls = type(branch)
    try:
        return OBJECT_SIZES[cls]
    except KeyError:
        pass
    if hasattr(branch, '__dict__'):
        names = list(vars(branch))   # Materialises the __dict__ of this single branch only.
    else:   # __slots__: the attributes are stored in the object itself.
        names = [name for name in cls.__slots__ if hasattr(branch, name)]
    k = 2000
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    objs = [None] * k
    start = tracemalloc.get_traced_memory()[0]
    for i in range(k):
        obj = cls.__new__(cls)
        for name in names:
            setattr(obj, name, None)
        objs[i] = obj
    size = (tracemalloc.get_traced_memory()[0] - start) / k
    if not was_tracing:
        tracemalloc.stop()
    del objs
    OBJECT_SIZES[cls] = size
    return size


def account(dict_branches, n_total=None, lattice=None):
    seen = set()
    comp = {k: 0 for k in ['bit_vector', 'attributes', 'children', 'queue', 'object', 'id_branch',
                           'scalars', 'n_classes', 'memo dict']}
    comp['memo dict'] = sizeof(dict_branches, seen)
    states = {'expanded': [0, 0], 'unexpanded & complete': [0, 0], 'unexpanded & incomplete (frontier)': [0, 0]}
    bv_by_state = {k: 0 for k in states}
    n_bv_stored = 0

    for branch in dict_branches.values():
        # Attributes are read with getattr only: touching branch.__dict__ would allocate it (Python >= 3.11).
        comp['object'] += object_size(branch)
        comp['id_branch'] += sizeof(branch.id_branch, seen)
        bv = branch.bit_vector
        bv_size = sizeof(bv, seen)
        n_bv_stored += bv is not None
        comp['bit_vector'] += bv_size
        attrs = getattr(branch, 'attributes', None)
        if attrs is None:
            attrs = getattr(branch, 'attributes_categories', None)
        comp['attributes'] += sizeof(attrs, seen)
        if hasattr(attrs, 'mask'):   # Shared AttributeSet: count its tuple and bitmask once.
            comp['attributes'] += sizeof(attrs.attributes, seen) + sizeof(attrs.mask, seen)
        comp['children'] += sizeof(branch.children, seen) + sum(sizeof(c, seen) for c in branch.children.values())
        q = sizeof(branch.queue, seen)
        for tup in branch.queue:
            q += sizeof(tup, seen) + sizeof(tup[0], seen) + sizeof(tup[1], seen) + sizeof(tup[3], seen)
        comp['queue'] += q
        for key in ('value', 'value_terminal', 'value_greedy', 'freq', 'pred', 'n_samples', 'n_ones', 'depth'):
            v = getattr(branch, key, None)
            if isinstance(v, (float, np.generic)) or (isinstance(v, int) and not isinstance(v, bool) and abs(v) > 256):
                comp['scalars'] += sizeof(v, seen)   # Small ints are interned by CPython: free.
        n_classes = getattr(branch, 'n_classes', None)
        comp['n_classes'] += sizeof(n_classes, seen)
        if isinstance(n_classes, tuple):   # Ints above 256 are separate objects (smaller ones are shared by CPython).
            comp['n_classes'] += sum(sizeof(c, seen) for c in n_classes if c > 256)

        if branch.children:
            st = 'expanded'
        elif branch.complete:
            st = 'unexpanded & complete'
        else:
            st = 'unexpanded & incomplete (frontier)'
        states[st][0] += 1
        bv_by_state[st] += bv_size

    if lattice is not None and hasattr(lattice, 'attribute_sets'):   # Cache of the shared sets of attributes.
        comp['attributes'] += sizeof(lattice.attribute_sets, seen)
    total = sum(comp.values())
    return dict(comp=comp, total=total, states=states, bv_by_state=bv_by_state, n_total=n_total,
                n_nodes=len(dict_branches), n_bv_stored=n_bv_stored)


def fmt(b):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if abs(b) < 1024:
            return '%.1f %s' % (b, unit)
        b /= 1024
    return '%.1f TB' % b


def report(name, acc, iterations, runtime, traced=None, bit_vectors=None):
    comp, total, n = acc['comp'], acc['total'], acc['n_nodes']
    print('=' * 90)
    print('%s | bit_vectors=%s | n_samples=%d | iterations=%d | runtime=%.1fs | nodes=%d | accounted=%s%s'
          % (name, bit_vectors, acc['n_total'], iterations, runtime, n, fmt(total),
             (' | tracemalloc=%s' % fmt(traced)) if traced is not None else ''))
    print('-- by component')
    for k, v in sorted(comp.items(), key=lambda kv: -kv[1]):
        print('   %-20s %12s  %5.1f%%  (%7.1f B/node)' % (k, fmt(v), 100 * v / total, v / n))
    print('-- by node state (count, share of nodes, bit_vector bytes held)')
    for st, (cnt, _) in acc['states'].items():
        print('   %-38s %9d  %5.1f%%   bv=%s' % (st, cnt, 100 * cnt / n, fmt(acc['bv_by_state'][st])))
    print('-- bit vectors stored: %d (%.1f%% of the nodes), %s' % (acc['n_bv_stored'], 100 * acc['n_bv_stored'] / n, fmt(comp['bit_vector'])))


def run(name, time_limit, n_iter, track, trace, bit_vectors='none'):
    args = arguments[name]
    data = np.genfromtxt('../data/preprocessed/' + name + '.txt', delimiter=' ', dtype=int)
    for module in (branch_ordinal, branch_binary, branch_binary_multi):
        module.dict_branches.clear()
    alg = Branches(data, args['encoding'], bit_vectors=bit_vectors)
    TRACKER.__init__()
    if track:
        install_tracking(alg)
    if trace:
        tracemalloc.start()
        base = tracemalloc.get_traced_memory()[0]
    start = time()
    iterations = alg.solve(args['lambd'], n=n_iter, print_iter=min(args['print_iter'], 1000), time_limit=time_limit)
    runtime = time() - start
    traced = None
    if trace:
        traced = tracemalloc.get_traced_memory()[0] - base
        tracemalloc.stop()
    TRACKER.enabled = False
    acc = account(alg.dict_branches, alg.n_total, alg.lattice)
    report(name, acc, iterations, runtime, traced, bit_vectors)
    if track:
        print('-- bit_vector reads (%d iterations)' % TRACKER.iteration)
        for k, v in sorted(TRACKER.reads.items(), key=lambda kv: -kv[1]):
            print('   %-75s %10d' % (k, v))
        uninstall_tracking()
    alg.reinitialise()
    return acc


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=['monk2-o', 'tictactoe-o', 'monk2', 'tictactoe-f', 'careval-f'])
    p.add_argument('--time_limit', type=float, default=30)
    p.add_argument('--n', type=int, default=5000000)
    p.add_argument('--track', action='store_true', help='Instrument bit_vector reads (slower).')
    p.add_argument('--trace', action='store_true', help='Cross-check the accounting with tracemalloc (slower).')
    p.add_argument('--bit_vectors', type=str, default='none', help="Bit vector storage option, in {'none', 'packed'}.")
    a = p.parse_args()
    for name in a.datasets:
        run(name, a.time_limit, a.n, a.track, a.trace, a.bit_vectors)
