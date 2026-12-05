"""
Remaining attributes of the branches, as bitmasks.

A branch can only be split with respect to the attributes that do not appear in its literals. Storing a copy of these
attributes for every split (a set or a dict of up to q attributes, hundreds of bytes to kilobytes) takes a lot of memory
when there are many attributes. Instead, each branch stores the bitmask of its remaining attributes, a Python int whose
bit a is set if attribute a remains:

    - Removing attribute a when splitting is a single AND with the precomputed mask ~(1 << a), and the children of a
      split share the resulting int.
    - The remaining attributes are only listed, in increasing order, when the branch is expanded.
"""


def mask_of(attributes):
    """
    Description
    -----------------------
    Bitmask of a set of attributes.

    Parameters
    -----------------------
    attributes : Iterable of Ints, the attributes.

    Returns
    -----------------------
    Int, the bitmask: bit a is set if attribute a belongs to the set.
    """

    mask = 0
    for attribute in attributes:
        mask |= 1 << int(attribute)

    return mask


def clear_masks(n_attributes):
    """
    Description
    -----------------------
    Masks removing each attribute from a bitmask of attributes.

    Parameters
    -----------------------
    n_attributes : Int, the number of attributes.

    Returns
    -----------------------
    List of Ints, the ath mask is ~(1 << a): mask & clear_masks[a] removes attribute a from mask.
    """

    return [~(1 << attribute) for attribute in range(n_attributes)]


def attributes_of(mask, n_attributes):
    """
    Description
    -----------------------
    The attributes of a bitmask, in increasing order.

    Parameters
    -----------------------
    mask         : Int, bitmask of attributes.
    n_attributes : Int, the number of attributes.

    Returns
    -----------------------
    List of Ints, the attributes whose bit is set in mask, in increasing order.
    """

    return [attribute for attribute in range(n_attributes) if (mask >> attribute) & 1]
