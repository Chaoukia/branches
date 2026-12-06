"""
Class counts of the examples of a branch, with numpy.

The classes are encoded as integers 0, ..., K-1 (as required by the data format of Branches). np.bincount counts them
in a single pass in C, much faster than collections.Counter, which iterates over the examples in Python.

On small class vectors, however, the fixed cost of a few numpy calls exceeds that of Counter: below SMALL examples,
Counter is used.

The predicted class of a branch is the majority class. Ties are broken as collections.Counter.most_common breaks them,
so that the predictions are those of the original implementation: among the classes with the most examples, the one
that appears first in the data.
"""

import numpy as np
from collections import Counter

SMALL = 32   # Below this number of examples, Counter is faster than numpy (measured crossover: ~30-40 examples).


def majority(y, K=0):
    """
    Description
    -----------------------
    Majority class of a non-empty class vector and class counts.

    Parameters
    -----------------------
    y : 1D np.array of non-negative ints, the classes of the examples.
    K : Int, the minimum length of the counts (the number of classes), 0 to only count up to the largest class in y.

    Returns
    -----------------------
    pred   : Int, the majority class. Among the classes with the most examples, the one that appears first in y.
    pred_n : Int, the number of examples of class pred.
    counts : Tuple of Ints of length K, the kth entry is the number of examples of class k, or None if K is 0.
    """

    if len(y) < SMALL:
        if not K:
            pred, pred_n = Counter(y).most_common(1)[0]
            return int(pred), pred_n, None

        count = Counter(y).most_common()
        pred, pred_n = count[0]
        counts = [0] * K
        for k, n in count:
            counts[k] = n

        return int(pred), pred_n, tuple(counts)

    counts = np.bincount(y, minlength=K)
    pred = counts.argmax()
    pred_n = counts[pred]
    is_max = (counts == pred_n)
    if is_max.sum() > 1:   # Ties: the class that appears first in y, as collections.Counter.most_common.
        pred = y[np.argmax(is_max[y])]

    return int(pred), int(pred_n), (tuple(counts.tolist()) if K else None)


def class_counts(y, K):
    """
    Description
    -----------------------
    Class counts as a tuple of ints.

    Parameters
    -----------------------
    y : 1D np.array of non-negative ints, the classes of the examples.
    K : Int, the number of classes.

    Returns
    -----------------------
    Tuple of Ints of length K, the kth entry is the number of examples of class k.
    """

    if len(y) < SMALL:
        counts = [0] * K
        for k in y.tolist():
            counts[k] += 1

        return tuple(counts)

    return tuple(np.bincount(y, minlength=K).tolist())
