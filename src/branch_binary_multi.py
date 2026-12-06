import numpy as np
import heapq
from collections import Counter
from functools import lru_cache
from operator import add, sub


@lru_cache(maxsize=None)
def zeros(K):
    """The class counts of an empty branch, shared: (0, ..., 0) of length K."""
    return (0,) * K


def counts_of(count, K):
    """
    Description
    -----------------------
    Class counts as a tuple of ints.

    Parameters
    -----------------------
    count : Iterable of tuples (class, number of examples), as returned by Counter.most_common.
    K     : Int, the number of classes.

    Returns
    -----------------------
    Tuple of Ints of length K, the kth entry is the number of examples of class k.
    """

    counts = [0] * K
    for k, n in count:
        counts[k] = n

    return tuple(counts)
from nltk import Tree
from queue import Queue
from time import time
from bit_vectors import check_mode, pack, unpack, from_literals
from attribute_masks import mask_of, clear_masks, attributes_of

dict_branches = {}
"""
dict_branches : Dict, memo the Dynamic Programming.
                - key   : String, unique representation of a branch.
                - value : BranchMulti, stored branch.
"""

class BranchMulti:
    """
    Description
    -----------------------
    Class describing a branch.
    
    Class Attributes:
    -----------------------

    __slots__ fixes the attributes of the branches: it saves memory, as the search creates millions of them.
    """
    
    __slots__ = ('id_branch', 'attributes', 'bit_vector', 'depth', 'attribute_opt', 'terminal', 'complete', 'value',
                 'value_terminal', 'value_greedy', 'pred', 'n_samples', 'n_classes', 'children', 'queue')
    
    def __init__(self, id_branch, attributes, bit_vector, K, depth, max_depth):
        """
        Description
        -----------------------
        Constructor of class BranchMulti.

        Attributes & Parameters
        -----------------------
        id_branch        : String representing the branch.
        attributes       : Int, bitmask of the remaining attributes for potential splits (see module attribute_masks).
                           Shared by the children of a split.
        bit_vector       : bytes or None, the packed indicator vector of the data that the branch contains (see module bit_vectors).
                           Only stored with the 'packed' option and for branches that may still be expanded, None otherwise.
        children         : Dict: - keys   : Splitting attribute.
                                 - values : Tuple (left child, right child), the children of values 0 and 1 (an empty
                                            tuple if the split is degenerate).
        queue            : List in heap queue form. Its elements are tuples of the form (-value, value_complete, attribute, children):
                                - value          : Float, sum of values of the children nodes.
                                                   The reason we store it negative in the tuple is because heapq in python is not a max heapq.
                                - value_complete : Float, sum of the values of the complete children.
                                                   Initialised to 0, once a child is complete, it is popped from the children dictionary and its value is incremented to value_complete.
                                - attribute      : Int, splitting attribute.
                                - children       : Int, bitmask of the incomplete children (bit v for the child of value v): the children
                                                   for which search is still incomplete. As soon as a child is complete, its bit is cleared.
        attribute_opt    : Int, the optimal attribute.
        terminal         : Boolean, whether the branch is terminal or not. A branch is terminal if the terminal action at the branch is optimal.
        complete         : Boolean, whether the search down the branch is complete or not. The search is complete if one of these is true:
                                - The branch is terminal.
                                - The optimal split has been found.
        value            : Float in [0, 1], upper bound on the optimal value of the branch.
        value_terminal   : Float in [0, 1], value of taking the terminal action at the branch.
        value_greedy     : Float in [0, 1], the best calculated value so far.
        pred             : Int, the predicted class.
        n_samples        : Int, the number of observed examples in the branch. None if the branch has not been visited yet.
        """
        
        self.id_branch = id_branch
        self.attributes = attributes
        self.bit_vector = bit_vector
        self.depth = depth
        self.attribute_opt = None
        if attributes and (self.depth < max_depth):
            self.terminal = False
            self.complete = False

        else:
            self.terminal = True
            self.complete = True

        self.value = None
        self.value_terminal = None
        self.value_greedy = None
        self.pred = 0
        self.n_samples = None
        self.n_classes = zeros(K)
        self.children = {}
        self.queue = []
        dict_branches[self.id_branch] = self    # Add the branch to the memo.
        
    def set_value(self, value):
        """
        Description
        -----------------------
        Set the value of the branch.
        
        Parameters
        -----------------------
        value : Float in [0, 1], estimated value of the branch.
        
        Returns
        -----------------------
        """
        
        self.value = value
        
    def evaluate_terminal(self, y, n_total, n_samples=None, n_classes=None):
        """
        Description
        -----------------------
        Evaluate the terminal action.

        Parameters
        -----------------------
        y         : 1D np.array, predictor column at the branch.
        n_total   : Int, the total number of samples in the training set.
        n_samples : Int, the number of observed examples in the branch. None if the branch has not been visited yet.
        n_classes : Tuple of Ints of length K, the kth entry is the number of examples of class k.

        Returns
        -----------------------
        """
        
        if n_samples is not None:
            self.n_samples = n_samples
            self.n_classes = n_classes
            pred = max(range(len(n_classes)), key=n_classes.__getitem__)   # The first class with the most examples, as np.argmax.
            pred_n = n_classes[pred]
            self.pred = pred
            value = pred_n/n_total
            self.value_terminal = value
            self.value_greedy = value

            return n_samples/n_total

        n_samples = y.shape[0]
        self.n_samples = n_samples
        if n_samples == 0:          # If there are no samples in the branch, cut it.
            self.complete = True
            self.value = 0
            self.value_terminal = 0
            self.value_greedy = 0
            return 0

        else:
            count = Counter(y).most_common()
            pred, pred_n = count[0]
            self.pred = int(pred)
            self.n_classes = counts_of(count, len(self.n_classes))

            value = pred_n/n_total
            self.value_terminal = value
            self.value_greedy = value
            return n_samples/n_total
            
    def evaluate(self, y, lambd, n_total, n_samples=None, n_classes=None):
        """
        Description
        -----------------------
        Estimate the upper bound of the value of the branch.

        Parameters
        -----------------------
        y         : 1D np.array, predictor column at the branch.
        lambd     : Float in [0, 1], the complexity parameter.
        n_total   : Int, the total number of samples in the training set.
        n_samples : Int, the number of observed examples in the branch. None if the branch has not been visited yet.
        n_classes : Tuple of Ints of length K, the kth entry is the number of examples of class k.

        Returns
        -----------------------
        """
        
        # Only evaluate the branch if it has not been evaluated before.
        if self.value is None:
            freq = self.evaluate_terminal(y, n_total, n_samples, n_classes)   # When the branch is explored for the first time, evaluate it.
            if not self.terminal:   # If the branch can still be split because there are still available attributes.
                value_split = -lambd + freq
                self.set_value(max(value_split, self.value_terminal))
                if self.value == self.value_terminal:
                    self.complete, self.terminal = True, True   # The terminal action has been proven to be the best at this branch.

            else:    # If the branch can no longer be split because there are no more available attributes.
                self.set_value(self.value_terminal)
            
    def compact(self):
        """
        Description
        -----------------------
        Release the search structures of a complete branch. Once a branch is complete, the search never selects nor
        expands it again, and only reads its value and statistics: its queue and the children of its non-optimal
        attributes are no longer used. Only the children of the optimal attribute are kept, to retrieve the solution
        (infer, predict and plot_tree), and none if the branch is terminal. The children themselves are not affected:
        they remain in the memo, and in the children of their other parents.
        
        Parameters
        -----------------------
        
        Returns
        -----------------------
        """
        
        if self.terminal or (self.attribute_opt is None):
            self.children = {}
            
        else:
            self.children = {self.attribute_opt: self.children[self.attribute_opt]}
            
        self.queue = []

    def split_(self, data, lambd, attribute, n_total, K, max_depth, store, clear_masks):
        """
        Description
        -----------------------
        Split a branch.

        Parameters
        -----------------------
        X_branch      : 1D np.array, attribute vector at the branch we want to split.
        y_branch      : 1D np.array, class vector at the branch we want to split.
        lambd         : Float in [0, 1], the complexity parameter.
        attribute     : Int, the attribute to use for the split. Note that the attribute has to be among the keys of dictionary attributes_categories.
        n_total       : Int, the total number of samples in the training set.

        Returns
        -----------------------
        """

        id_branch_left = str((attribute, 0))
        id_branch_right = str((attribute, 1))
        self.children[attribute] = ()   # Placeholder, replaced by the tuple (left child, right child) once both are built.
        children_queue = 0       # Bitmask of the incomplete children (bit v for the child of value v), stored in the queue.
        X_branch, y_branch = data[:, attribute], data[:, -1]

        # Constructing the right child.
        bit_vector_right = (X_branch == 1)
        n_samples_right = int(np.count_nonzero(bit_vector_right))
        if (n_samples_right == self.n_samples) or (n_samples_right == 0):
            return
        
        y_branch_right = y_branch[bit_vector_right]    # Data corresponding to the current child node.
        n_classes_right = counts_of(Counter(y_branch_right).most_common(), K)
            
        attributes_children = self.attributes & clear_masks[attribute]
        branch_right = BranchMulti(id_branch_right, attributes_children, None, K, self.depth + 1, max_depth)
        branch_right.evaluate(None, lambd, n_total, n_samples_right, n_classes_right)
        if store and (not branch_right.complete):   # Complete branches are never expanded: their bit vector is never needed.
            branch_right.bit_vector = pack(bit_vector_right)

        # Constructing the left child.
        branch_left = BranchMulti(id_branch_left, attributes_children, None, K, self.depth + 1, max_depth)
        branch_left.evaluate(None, lambd, n_total, self.n_samples - n_samples_right, tuple(map(sub, self.n_classes, n_classes_right)))
        if store and (not branch_left.complete):
            branch_left.bit_vector = pack(~bit_vector_right)

        self.children[attribute] = (branch_left, branch_right)

        value_children_complete = 0
        key = None                    # The key, in children_queue, of the most promising branch to explore.
        value_greedy_min = np.inf     # Initialising the minimum value_greedy among the children branches to consider.
        value_children = branch_left.value + branch_right.value
        value_children_greedy = branch_left.value_greedy + branch_right.value_greedy
        if branch_left.complete:
            value_children_complete += branch_left.value

        else:
            children_queue |= 1
            key = 0
            value_greedy_min = branch_left.value_greedy

        if branch_right.complete:
            value_children_complete += branch_right.value

        else:
            children_queue |= 2
            if branch_right.value_greedy < value_greedy_min:
                key = 1

#        heapq.heappush(self.queue, (-value_children, value_children_complete, attribute, children_queue, key))
        heapq.heappush(self.queue, (-value_children, -value_children_complete, attribute, children_queue, key))
        value_children_greedy = -lambd + value_children_greedy
        if value_children_greedy > self.value_greedy:
            self.attribute_opt = attribute
            self.value_greedy = value_children_greedy

    def split(self, y, attribute, attribute_parent, parent, lambd, sorted_branch, n_total, K, max_depth, bit_vector, masks, store, clear_masks):
        """
        Description
        -----------------------
        Split a branch.

        Parameters
        -----------------------
        X_branch      : 1D np.array, attribute vector at the branch we want to split.
        y_branch      : 1D np.array, class vector at the branch we want to split.
        lambd         : Float in [0, 1], the complexity parameter.
        sorted_branch : List of tuples (attribute, value) representing the branch. Sorted by the attribute.
        attribute     : Int, the attribute to use for the split. Note that the attribute has to be among the keys of dictionary attributes_categories.
        n_total       : Int, the total number of samples in the training set.
        max_depth     : Int, the maximum depth of the branches.
        bit_vector    : 1D np.array of booleans, indicator vector of the data that the branch contains.
        masks         : List such that masks[attribute][value] is the indicator vector of (data[:, attribute] == value).
        store         : Boolean, whether to store the packed bit vectors of the new children that may be expanded later.
        clear_masks   : List of Ints, mask & clear_masks[a] removes attribute a from bitmask mask (see module attribute_masks).

        Returns
        -----------------------
        """

        attribute_category_left = str((attribute, 0))
        sorted_branch_left = sorted(sorted_branch + [attribute_category_left])
        id_branch_left = ''.join(sorted_branch_left)
        id_branch_right = id_branch_left.replace(attribute_category_left, str((attribute, 1)))
        self.children[attribute] = ()   # Placeholder, replaced by the tuple (left child, right child) once both are built.
        children_queue = 0       # Bitmask of the incomplete children (bit v for the child of value v), stored in the queue.
        
        try:
            branch_left = dict_branches[id_branch_left]
            if (branch_left.n_samples == self.n_samples) or (branch_left.n_samples == 0):
                return
                
            try:
                branch_right = dict_branches[id_branch_right]

            except KeyError:
                bit_vector_right = np.logical_and(bit_vector, masks[attribute][1])   # Equals the branch AND NOT its left child.
                branch_right = BranchMulti(id_branch_right, branch_left.attributes, None, K, self.depth + 1, max_depth)
                branch_right.evaluate(None, lambd, n_total, self.n_samples - branch_left.n_samples, tuple(map(sub, self.n_classes, branch_left.n_classes)))
                if store and (not branch_right.complete):   # Complete branches are never expanded: their bit vector is never needed.
                    branch_right.bit_vector = pack(bit_vector_right)

        except KeyError:
            try:
                branch_right = dict_branches[id_branch_right]
                if (branch_right.n_samples == self.n_samples) or (branch_right.n_samples == 0):
                    return
                
            except KeyError:
                # Calculating the bit vector of the right child.
                try:
                    parent.children[attribute][1]

                except (KeyError, IndexError): # If the parent has no child with respect to attribute, then this attribute should not be considered further.
                    return

                bit_vector_right = np.logical_and(bit_vector, masks[attribute][1])   # Equals the branch AND the parent's right child w.r.t. attribute.
                    
                n_samples_right = int(np.count_nonzero(bit_vector_right))
                if (n_samples_right == self.n_samples) or (n_samples_right == 0):
                    return

                attributes_children = self.attributes & clear_masks[attribute]
                branch_right = BranchMulti(id_branch_right, attributes_children, None, K, self.depth + 1, max_depth)
                
                sorted_branch_sibling = sorted_branch[:-1] + [str((attribute_parent, 1 - int(sorted_branch[-1][-2])))]  # Sorted branch list of the sibling of the branch being split.
                sorted_branch_sibling_left = sorted(sorted_branch_sibling + [attribute_category_left])
                id_branch_sibling_left = ''.join(sorted_branch_sibling_left)  # Id of the left child of the sibling when splitting with respect to attribute.
                id_branch_sibling_right = id_branch_sibling_left.replace(attribute_category_left, str((attribute, 1)))  # Id of the right child.
                try:
                    branch_sibling_right = dict_branches[id_branch_sibling_right]
                    n_classes_right = tuple(map(sub, parent.children[attribute][1].n_classes, branch_sibling_right.n_classes))

                except KeyError:
                    try:
                        branch_sibling_left = dict_branches[id_branch_sibling_left]
                        n_classes_right = tuple(map(add, map(sub, parent.children[attribute][1].n_classes, parent.children[attribute_parent][1 - int(sorted_branch[-1][-2])].n_classes), branch_sibling_left.n_classes))

                    except KeyError:
                        n_classes_right = counts_of(Counter(y[bit_vector_right]).most_common(), K)

                branch_right.evaluate(None, lambd, n_total, n_samples_right, n_classes_right)
                if store and (not branch_right.complete):
                    branch_right.bit_vector = pack(bit_vector_right)

            parent.children[attribute][0]   # Kept from the original implementation, which looks this child up here.
            branch_left = BranchMulti(id_branch_left, branch_right.attributes, None, K, self.depth + 1, max_depth)
            branch_left.evaluate(None, lambd, n_total, self.n_samples - branch_right.n_samples, tuple(map(sub, self.n_classes, branch_right.n_classes)))
            if store and (not branch_left.complete):   # Equals the branch AND the parent's left child w.r.t. attribute.
                branch_left.bit_vector = pack(np.logical_and(bit_vector, masks[attribute][0]))

        self.children[attribute] = (branch_left, branch_right)

        value_children_complete = 0
        key = None                    # The key, in children_queue, of the most promising branch to explore.
        value_greedy_min = np.inf     # Initialising the minimum value_greedy among the children branches to consider.
        value_children = branch_left.value + branch_right.value
        value_children_greedy = branch_left.value_greedy + branch_right.value_greedy
        if branch_left.complete:
            value_children_complete += branch_left.value

        else:
            children_queue |= 1
            key = 0
            value_greedy_min = branch_left.value_greedy

        if branch_right.complete:
            value_children_complete += branch_right.value

        else:
            children_queue |= 2
            if branch_right.value_greedy < value_greedy_min:
                key = 1

#        heapq.heappush(self.queue, (-value_children, value_children_complete, attribute, children_queue, key))
        heapq.heappush(self.queue, (-value_children, -value_children_complete, attribute, children_queue, key))
        value_children_greedy = -lambd + value_children_greedy
        if value_children_greedy > self.value_greedy:
            self.attribute_opt = attribute
            self.value_greedy = value_children_greedy

        
class LatticeMulti:
    """
    Description
    -----------------------
    Class describing a lattice for binary classification problems with binary predictors.
    
    Class Attributes:
    -----------------------    
    """
    
    def __init__(self, attributes, n_total, K, max_depth, data, bit_vectors='none'):
        """
        Description
        -----------------------
        Constructor of class Lattice.

        Attributes & Parameters
        -----------------------
        attributes  : Set of the attributes indices.
        n_total     : Int, the total number of data examples.
        max_depth   : Int, the maximum depth of the branches.
        data        : 2D np.array, data matrix, the last column is the class vector.
        bit_vectors : String in {'none', 'packed'}, how the bit vectors of the branches are stored (see module bit_vectors).
        masks       : List such that masks[attribute][value] is the indicator vector of (data[:, attribute] == value).
                      As in the splits, the left value 0 is the complement of the right value 1.
        """
        
        self.n_total = n_total
        self.K = K
        self.max_depth = max_depth
        check_mode(bit_vectors)
        self.bit_vectors = bit_vectors
        self.masks = []
        for attribute in range(data.shape[1] - 1):
            mask_right = (data[:, attribute] == 1)
            self.masks.append((~mask_right, mask_right))

        self.n_attributes = data.shape[1] - 1
        self.clear_masks = clear_masks(self.n_attributes)   # Bitmasks of the remaining attributes (see module attribute_masks).
        self.root = BranchMulti('', mask_of(attributes), None, K, 0, max_depth)
        self.dict_branches = dict_branches

    def initialise(self, data, lambd):
        """
        Description
        -----------------------
        Initialise the lattice by running a first iteration expanding the root.

        Attributes & Parameters
        -----------------------
        """
        
        self.root.evaluate(data[:, -1], lambd, self.n_total)
        for attribute in attributes_of(self.root.attributes, self.n_attributes):
            self.root.split_(data, lambd, attribute, self.n_total, self.K, self.max_depth, self.bit_vectors == 'packed', self.clear_masks)

        if self.root.queue:
            value_max = -self.root.queue[0][0] - lambd
            self.root.set_value(value_max)
            if not self.root.queue[0][-2]:
                self.root.complete = True   # The root is complete if its best set of children is complete (children_queue is empty).
                
            if self.root.value <= self.root.value_terminal:
                self.root.complete, self.root.terminal = True, True
                self.root.set_value(self.root.value_terminal)

        else:
            self.root.complete, self.root.terminal = True, True
            self.root.set_value(self.root.value_terminal)

        if self.root.complete:
            self.root.compact()
        
    def select(self):
        """
        Description
        -----------------------
        Select the most promising branch.

        Parameters
        -----------------------
        
        Returns
        -----------------------
        branch        : Branch, the selected branch.
        sorted_branch : List of tuples (attribute, value) representing the branch. Sorted by the attribute.
        path          : List of the branches on the selection path.
        literals      : List of tuples (attribute, value), the literals of the branch in the order of the selection path.
        """
        
        branch = self.root
        sorted_branch, path, literals = [], [branch], []
        while (branch.children) and (not branch.complete):
            attribute, key = branch.queue[0][2], branch.queue[0][4]
            branch = branch.children[attribute][key]
            sorted_branch.append(str((attribute, key)))
            literals.append((attribute, key))
            path.append(branch)
            
        return branch, sorted_branch, path, literals

    def expand(self, branch, parent, data, lambd, sorted_branch, literals):
        """
        Description
        -----------------------
        Expand a branch.
        
        Parameters
        -----------------------
        branch        : Branch, the branch to expand.
        data          : 2D np.array, data matrix, the last column is the class vector.
        lambd         : Float in [0, 1], the complexity parameter.
        sorted_branch : List of tuples (attribute, value) representing the branch. Sorted by the attribute.
        literals      : List of tuples (attribute, value), the literals of the branch.
        
        Returns
        -----------------------
        """
        
        if branch.children:
            raise ValueError('The branch has already been expanded.')
            
        if branch.bit_vector is not None:
            bit_vector = unpack(branch.bit_vector, self.n_total)
            branch.bit_vector = None    # The bit vector of a branch is no longer needed once it is expanded.

        else:
            bit_vector = from_literals(literals, self.masks, self.n_total)

        store = (self.bit_vectors == 'packed')
        y = data[:, -1]
        attribute_parent = parent.queue[0][2]
        for attribute in attributes_of(branch.attributes, self.n_attributes):
            branch.split(y, attribute, attribute_parent, parent, lambd, sorted_branch, self.n_total, self.K, self.max_depth, bit_vector, self.masks, store, self.clear_masks)

        if branch.queue:
            value_max = -branch.queue[0][0] - lambd
            branch.set_value(value_max)
            if not branch.queue[0][-2]:
                branch.complete = True   # The branch is complete if its best set of children is complete (children_queue is empty).
                
            if branch.value <= branch.value_terminal:
                branch.complete, branch.terminal = True, True
                branch.set_value(branch.value_terminal)

        else:
            branch.complete, branch.terminal = True, True
            branch.set_value(branch.value_terminal)

        if branch.complete:
            branch.compact()
                        
    def update_parent(self, branch_parent, lambd):
        """
        Description
        -----------------------
        Update a parent branch during Backpropagation.
        
        Parameters
        -----------------------
        lambd : Float in [0, 1], the complexity parameter.
        
        Returns
        -----------------------
        """

        attributes_treated = set()
#        value_neg, value_complete, attribute, children, key = branch_parent.queue[0]
        value_neg, value_complete_neg, attribute, children, key = branch_parent.queue[0]
        while attribute not in attributes_treated:
            value = -value_neg
            value_complete = -value_complete_neg
            if not children:
                branch_parent.complete = True
                branch_parent.attribute_opt = attribute
                branch_parent.value_greedy = max(branch_parent.value_greedy, -lambd + value)
                branch_parent.set_value(max(branch_parent.value_terminal, -lambd + value))
                if branch_parent.value == branch_parent.value_terminal:
                    branch_parent.terminal = True
                    branch_parent.attribute_opt = None
                
                return
    
            value = value_complete
            value_greedy = value_complete
            value_greedy_min = np.inf
            children_attribute = branch_parent.children[attribute]
            categories_to_discard = 0
            for category in (0, 1):
                if not (children >> category) & 1:   # Bitmask of the incomplete children.
                    continue

                branch_child = children_attribute[category]
                value += branch_child.value
                value_greedy += branch_child.value_greedy
                if branch_child.complete:
                    categories_to_discard |= 1 << category
                    value_complete += branch_child.value
                    
                elif branch_child.value_greedy < value_greedy_min:
                    value_greedy_min = branch_child.value_greedy
                    key = category

            children &= ~categories_to_discard
    
            value_greedy = -lambd + value_greedy
            if value_greedy > branch_parent.value_greedy:
                branch_parent.attribute_opt = attribute
                branch_parent.value_greedy = value_greedy
            
#            tuple_new = (-value, value_complete, attribute, children, key)
            tuple_new = (-value, -value_complete, attribute, children, key)
            heapq.heapreplace(branch_parent.queue, tuple_new)
            attributes_treated.add(attribute)
#            value_neg, value_complete, attribute, children, key = branch_parent.queue[0]
            value_neg, value_complete_neg, attribute, children, key = branch_parent.queue[0]

#        value_neg, value_complete, attribute, children, key = branch_parent.queue[0]
        value_neg, value_complete_neg, attribute, children, key = branch_parent.queue[0]
        value = -value_neg
        value_complete = -value_complete_neg
        branch_parent.set_value(max(-lambd + value, branch_parent.value_terminal))
        if branch_parent.value == branch_parent.value_terminal:
            branch_parent.complete, branch_parent.terminal = True, True
            branch_parent.attribute_opt = None
            return
            
        if not children:
            branch_parent.complete = True   # The parent branch is complete if its best set of children is composed of complete branches.

    def backpropagate(self, path, lambd):
        """
        Description
        -----------------------
        Backpropagate the value of a branch.
        
        Parameters
        -----------------------
        path  : List of the branches on the selection path.
        lambd : Float in [0, 1], the complexity parameter.
        
        Returns
        -----------------------
        """
        
        length = len(path)
        index_parent = -2
        while index_parent >= -length:
            branch_parent = path[index_parent]
            self.update_parent(branch_parent, lambd)
            if branch_parent.complete:
                branch_parent.compact()

            index_parent -= 1
            
    def infer(self):
        """
        Description
        --------------
        Retrieve the terminal branches of the optimal DT.
        
        Parameters
        --------------
        
        Returns
        --------------
        branches : List, the branches constituting the optimal DT.
        splits   : Int, the number of splits in the optimal DT.
        """
        
        branches = []
        splits = 0
        queue = Queue()
        queue.put(self.root)
        while not queue.empty():
            branch = queue.get()
            if (branch.terminal) or (not branch.children) or (branch.attribute_opt is None):
                branches.append(branch)
                
            else:
                splits += 1
                children_opt = branch.children[branch.attribute_opt]
                for child in children_opt:
                    queue.put(child)
                    
        return branches, splits

    def predict(self, X):
        """
        Description
        --------------
        Predict the class of example X.
        
        Parameters
        --------------
        X : 1D np.array, the example we want to classify.
        
        Returns
        --------------
        Int, the predicted class of X.
        """

        branch = self.root
        while (not branch.terminal) and (branch.children) and (branch.attribute_opt is not None):
            branch = branch.children[branch.attribute_opt][X[branch.attribute_opt]]

        return branch.pred
            
    def build_string_node(self, branch, show_classes):
        """
        Description
        --------------
        Build string representation (with parentheses) of the optimal subtree rooted at branch.
        
        Parameters
        --------------
        branch       : Branch, the branch from which we want to build the optimal subtree.
        show_classes : Boolean, whether to show the predicted classes or not.
        
        Returns
        --------------
        String representation of the optimal subtree rooted at branch.
        """
        
        string = ''
        if (branch.terminal) or (not branch.children) or (branch.attribute_opt is None):
            if show_classes:
                return 'Y=' + str(branch.pred) + ' '

            else:
                return ''
        
        children_opt = branch.children[branch.attribute_opt]
        for category in range(2):
            child = branch.children[branch.attribute_opt][category]
            string += '(X_' + str(branch.attribute_opt) + '=' + str(category) + ' ' + self.build_string_node(child, show_classes) + ') '

        return string
    
    def build_string(self, show_classes=True):
        """
        Description
        --------------
        Build string representation of the optimal Decision Tree.
        
        Parameters
        --------------
        show_classes : Boolean, whether to show the predicted classes or not.
        
        Returns
        --------------
        String representation of the optimal Decision Tree.
        """
        
        return '( ' + self.build_string_node(self.root, show_classes) + ')'
    
    def plot_tree(self, show_classes=True):
        """
        Description
        --------------
        Plot the decision tree.
        
        Parameters
        --------------
        show_classes : Boolean, whether to show the predicted classes or not.
        
        Returns
        --------------
        nltk tree object, visualize the optimal Decision Tree.
        """

        return Tree.fromstring(self.build_string(show_classes))

