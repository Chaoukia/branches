import numpy as np
import heapq
from queue import Queue
from collections import Counter
from branches.core import SearchNode, SearchGraph


class SearchNodeMulitWayMultiClass(SearchNode):
    """
    SearchNode in multi-class classification with multi-way splits Decision Trees.
    """

    def __init__(
            self, 
            id_branch: str, 
            bit_vector: np.array, 
            depth: int, 
            max_depth: int, 
            attributes_categories: dict[int, int]
        ) -> None:
        """
        id_branch         : String representing the branch of the Search Node.
        bit_vector        : 1D np.array, indicator vector of the data contained in the branch.
        depth             : Int, the depth of the branch.
        max_depth         : Int, maximum allowed depth for search.
        children          : Dict: - keys   : Splitting attribute.
                            - values : Dict: - keys   : Value of the splitting attribute.
                            - values : The corresponding branch.
        queue             : List in heap queue form. Its elements are tuples of the form (-value, value_complete, attribute, children):
                            - value          : Float, sum of values of the children nodes.
                                               The reason we store it negative in the tuple is because heapq in python is in min heapq form.
                            - value_complete : Float, sum of the values of the complete children.
                                               Initialised to 0, once a child is complete, it is popped from the children dictionary and its value is incremented to value_complete.
                            - attribute      : Int, splitting attribute.
                            - children       : Dictionary of the same form as the class attribute children. 
                                               The difference is that this one only keeps incomplete children (children for which search is still incomplete).
                                               As soon as a child is complete, it is popped out of the dictionary.
        optimal_attribute : Int, the optimal attribute.
        terminal          : Boolean, whether the branch is terminal or not. A branch is terminal if the terminal action at the branch is optimal.
        complete          : Boolean, whether the search down the branch is complete or not. The search is complete if one of these is true:
                            - The branch is terminal.
                            - The optimal split has been found.
        value             : Float in [0, 1], upper bound on the optimal value of the branch.
        value_terminal    : Float in [0, 1], value of taking the terminal action at the branch.
        value_greedy      : Float in [0, 1], the best calculated value so far.
        freq              : Float in [0, 1], the proportion of samples in the branch.
        pred              : Int, the predicted class.
        """


        super().__init__(id_branch, bit_vector, depth, max_depth)
        self.attributes_categories = attributes_categories
        if self.attributes_categories and (self.depth < max_depth):
            self.terminal = False
            self.complete = False
            
        else:
            self.terminal = True
            self.complete = True

    def evaluate_terminal(self, y: np.array, n_total: int) -> None:
        """
        Description
        -----------------------
        Evaluate the terminal action.
        
        Parameters
        -----------------------
        y        : 1D np.array, predictor column at the branch.
        n_total  : Int, the total number of samples in the training set.
        
        Returns
        -----------------------
        """
        
        n_samples = y.shape[0]
        if n_samples == 0:
            self.complete = True     # If there are no samples in the branch, cut it.
            self.value, self.value_terminal, self.value_greedy, self.freq = 0, 0, 0, 0
            
        else:
            counts = np.bincount(y)
            self.pred = np.argmax(counts)
            pred_count = counts[self.pred]
            self.set_freq(n_samples/n_total)
            self.set_value_terminal(pred_count/n_total)
            self.set_value_greedy(self.value_terminal)

    def evaluate(self, y: np.array, lambd: float, n_total: int) -> None:
        """
        Description
        -----------------------
        Estimate the upper bound of the value of the branch.
        
        Parameters
        -----------------------
        y        : 1D np.array, predictor column at the branch.
        lambd    : Float in [0, 1], the complexity parameter.
        n_total  : Int, the total number of samples in the training set.
        
        Returns
        -----------------------
        """
        
        # Only evaluate the branch if it has not been evaluated before.
        if self.value is None:
            self.evaluate_terminal(y, n_total)
            if not self.terminal:   
                value_split = -lambd + self.freq
                self.set_value(max(value_split, self.value_terminal))
                # If the terminal action is optimal, this branch must be flagged terminal and complete.
                if self.value == self.value_terminal:
                    self.complete, self.terminal = True, True
                    
            else:
                self.set_value(self.value_terminal)

    def split(
            self, 
            X_branch: np.array, 
            y_branch: np.array, 
            lambd: float, 
            sorted_branch: list[tuple[int, int]], 
            attribute: int, 
            n_total: int, 
            node_map: dict[str, SearchNode] | None=None
        ) -> None:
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
        
        Returns
        -----------------------
        """

        if attribute in self.attributes_categories:
            raise ValueError(f"Attribue {attribute} has already been used to construct branch {self.id_branch}")
        
        if attribute in self.children:
            raise ValueError(f"Branch {self.id_branch} has already been split with respect to attribute {attribute}")
            
        self.children[attribute] = {}
        children_queue = {}      # The dictionary of incomplete children that we store in the queue.
        attributes_categories_children = self.attributes_categories.copy()
        attributes_categories_children.pop(attribute)
        value_children, value_children_complete, value_children_greedy = 0, 0, 0
        key = None                    # The key, in children_queue, of the most promising branch to explore.
        value_greedy_min = np.inf     # Initialising the minimum value_greedy among the children branches to consider.
        bit_vector = self.bit_vector.copy()     # Create the child's bit vactor as a copy of its parent's bit vector.
        for category in range(self.attributes_categories[attribute]):
            attribute_value_child = str((attribute, category))
            sorted_branch_child = sorted(sorted_branch + [attribute_value_child])
            id_branch_child = ''.join(sorted_branch_child)
            # Check whether the child has been cached.
            try:
                branch_child = node_map[id_branch_child]

            except KeyError:
                indices = (X_branch == category)
                bit_vector_child = bit_vector.copy()     # Create the child's bit vecotr as a copy of its parent's bit vector.
                bit_vector_child[bit_vector] = indices   # Update the ones in the child's bit vector with the indices corresponding to the data that the child contains.
                bit_vector[bit_vector_child] = 0
                branch_child = SearchNodeMulitWayMultiClass(
                    id_branch_child,  
                    bit_vector_child, 
                    self.depth + 1, 
                    self.max_depth, 
                    attributes_categories_children
                )
                branch_child.evaluate(y_branch[indices], lambd, n_total)    # When the branch is explored for the first time, we have to evaluate it.
                                                                            # Otherwise, its value has already been estimated and maybe updated through other routes.
                np.invert(indices, out=indices)
                X_branch = X_branch[indices]            # Data corresponding to the remaining children nodes.
                y_branch = y_branch[indices]            # Data corresponding to the remaining children nodes.

            value_children += branch_child.value
            value_children_greedy += branch_child.value_greedy
            if branch_child.complete:
                value_children_complete += branch_child.value

            else:
                children_queue[category] = branch_child
                if branch_child.value_greedy < value_greedy_min:
                    key = category
                    value_greedy_min = branch_child.value_greedy

            self.children[attribute][category] = branch_child

        heapq.heappush(self.queue, (-value_children, -value_children_complete, attribute, children_queue, key))
        value_children_greedy = -lambd + value_children_greedy
        if value_children_greedy > self.value_greedy:
            self.optimal_attribute = attribute
            self.set_value_greedy(value_children_greedy)



















