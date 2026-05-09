import numpy as np
from queue import Queue
from time import time


class SearchNode:
    """
    Asbtract class for nodes in the AND/OR Hypergraph
    """

    def __init__(
            self, 
            id_branch: str, 
            bit_vector: np.array, 
            depth: int, 
            max_depth: int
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


        self.id_branch = id_branch
        self.bit_vector = bit_vector
        self.depth = depth
        self.max_depth = max_depth
        self.children = {}
        self.queue = []
        self.optimal_attribute = None
        self.terminal = False
        self.complete = False
        self.value = None
        self.value_terminal = None
        self.value_greedy = None
        self.freq = None
        self.pred = 0

    def set_value(self, value: float) -> None:
        """
        Description
        -----------------------
        Set the value of the branch.
        
        Parameters
        -----------------------
        value : Float in [0, 1], estimated value (upper bound) of the branch.
        
        Returns
        -----------------------
        """
        
        self.value = value
        
    def set_value_terminal(self, value_terminal: float) -> None:
        """
        Description
        -----------------------
        Set the value of the terminal action at the branch.
        
        Parameters
        -----------------------
        value_terminal : Float in [0, 1], value of taking the terminal action at the branch.
        
        Returns
        -----------------------
        """
        
        self.value_terminal = value_terminal
        
    def set_value_greedy(self, value_greedy: float) -> None:
        """
        Description
        -----------------------
        Set the value of following the currently best estimated policy from the branch.
        
        Parameters
        -----------------------
        value_greedy : Float in [0, 1], best calculated value so far at the branch.
        
        Returns
        -----------------------
        """
        
        self.value_greedy = value_greedy
        
    def set_freq(self, freq: float) -> None:
        """
        Description
        -----------------------
        Set the freq attribute.
        
        Parameters
        -----------------------
        freq : Float in [0, 1], the proportion of samples in the branch.
        
        Returns
        -----------------------
        """
        
        self.freq = freq
        
    def set_pred(self, pred: int) -> None:
        """
        Description
        -----------------------
        Set the pred attribute.
        
        Parameters
        -----------------------
        pred : Int, the predicted class.
        
        Returns
        -----------------------
        """
        
        self.pred = pred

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

        raise NotImplementedError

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

        raise NotImplementedError
    
    def split(self) -> None:
        """
        Split the SearchNode with respect to an attribute.
        """

        raise NotImplementedError
    

class SearchGraph:
    """
    Asbtract class for AND/OR Hypergraphs
    """

    def __init__(self, n_total: int, max_depth: int) -> None:
        """
        n_total : Total number of data points.
        max_depth : Maximum depth allowed for search.
        node_map : dictionary mapping ids to nodes (instances of the SearchNode class).
        """

        self.n_total = n_total
        self.max_depth = max_depth
        self.node_map = {}

    def select(self):
        """
        Select the most promising branch according to the current value estimates.
        """

        raise NotImplementedError
    
    def expand(self):
        """
        Expand a branch, i.e. split it with respect to all of its available attributes.
        """

        raise NotImplementedError
    
    def backpropagate(self, path: list[SearchNode], lambd: float) -> None:
        """
        Backpropagate through the selection path.
        """

        raise NotImplementedError
    
    def update_parent(self, parent: SearchNode, lambd: float) -> None:
        """
        Update a parent SearchNode during backpropagation.
        """

        raise NotImplementedError
    
    def infer(self) -> tuple[list[SearchNode], int]:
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
            if (branch.terminal) or (not branch.children) or (branch.optimal_attribute is None):
                branches.append(branch)
                
            else:
                splits += 1
                children_opt = branch.children[branch.optimal_attribute]
                for child in children_opt.values():
                    queue.put(child)
                    
        return branches, splits