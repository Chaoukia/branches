"""
Storage of the bit vectors of the branches.

The bit vector of a branch is the indicator vector of the training examples that the branch contains. It is the
conjunction of the indicators of the branch's literals (attribute, value), so it can always be recovered from them:

    bit_vector(branch) = AND over the literals (a, v) of the branch of mask(a, v),   mask(a, v) = (X[:, a] == v)

A branch needs its bit vector only once, when it is expanded. Two storage options are offered, both leading to the
exact same search:

    - 'none'   : No bit vector is stored. It is recomputed from the branch's literals when the branch is expanded,
                 which costs one AND per literal (the depth of the branch) on top of the expansion.
    - 'packed' : Bit vectors are stored packed, 1 bit per example (as a bytes object, n/8 bytes instead of n), for the
                 branches that may still be expanded. They are discarded once the branch is expanded, and never stored
                 for complete branches, which are never expanded.
"""

import numpy as np

MODES = ('none', 'packed')


def check_mode(bit_vectors):
    """
    Description
    -----------------------
    Check the bit vector storage option.

    Parameters
    -----------------------
    bit_vectors : String in {'none', 'packed'}.

    Returns
    -----------------------
    """

    if bit_vectors not in MODES:
        raise ValueError("bit_vectors must be 'none' or 'packed'.")


def pack(bit_vector):
    """
    Description
    -----------------------
    Pack a bit vector, 1 bit per example.

    Parameters
    -----------------------
    bit_vector : 1D np.array of booleans.

    Returns
    -----------------------
    bytes, the packed bit vector.
    """

    return np.packbits(bit_vector).tobytes()


def unpack(packed, n_total):
    """
    Description
    -----------------------
    Unpack a bit vector packed by function pack.

    Parameters
    -----------------------
    packed  : bytes, the packed bit vector.
    n_total : Int, the total number of examples (the length of the bit vector).

    Returns
    -----------------------
    1D np.array of booleans, the bit vector.
    """

    return np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=n_total).view(bool)


def from_literals(literals, masks, n_total):
    """
    Description
    -----------------------
    Compute the bit vector of a branch from its literals.

    Parameters
    -----------------------
    literals : List of tuples (attribute, value), the literals of the branch, in any order.
    masks    : Indexable such that masks[attribute][value] is the 1D np.array of booleans (X[:, attribute] == value).
    n_total  : Int, the total number of examples.

    Returns
    -----------------------
    1D np.array of booleans, the bit vector of the branch.
    """

    if not literals:
        return np.ones(n_total, dtype=bool)   # The root contains all the examples.

    attribute, value = literals[0]
    bit_vector = masks[attribute][value].copy()
    for attribute, value in literals[1:]:
        np.logical_and(bit_vector, masks[attribute][value], out=bit_vector)

    return bit_vector
