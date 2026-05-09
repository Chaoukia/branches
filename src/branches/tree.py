import numpy as np
import warnings
from core import SearchNode


class Tree:
    """
    Class for Decision Trees.
    """

    def __init__(self, root: SearchNode) -> None:
        """
        root : SearchNode representing the root of the Decision Tree.
               an optimal Decision Tree is obtained from the root of a SearchGraph on which the Branches
               algorithm has been performed to termination.
        """

        self.root = root

    def predict(self, X: np.array) -> int:
        """
        Description
        --------------
        Predict the class of data point X.
        
        Parameters
        --------------
        X : 1D np.array, the example we want to classify.
        
        Returns
        --------------
        Int, the predicted class of X.
        """

        branch = self.root
        while (not branch.terminal) and (branch.children) and (branch.optimal_attribute is not None):
            # When an attribute has a value that was not observed during training, predict the class of the current branch (node).
            try:
                branch = branch.children[branch.optimal_attribute][X[branch.optimal_attribute]]

            except KeyError:
                warnings.warn(
                    f"""Input X={X} could not be properly sorted into a leaf because the value {X[branch.optimal_attribute]} 
                    of attribute {branch.optimal_attribute} was not observed during training."""
                )
                return branch.pred
                
        return branch.pred
    
    def build_string(self, show_classes: bool=True, compact: bool=False) -> str:
        """
        Description
        --------------
        Build string representation of the Decision Tree.
        
        Parameters
        --------------
        show_classes : Boolean, whether to show the predicted classes or not.
        compact      : Boolean, whether to show a compact representation of the Decision Tree.
                       Only useful for the non-binary attributes case.
        
        Returns
        --------------
        String representation of the optimal Decision Tree.
        """

        if compact:
            return '( ' + self.build_string_node_compact(self.root, show_classes) + ')'

        else:
            return '( ' + self.build_string_node(self.root, show_classes) + ')'
    
    def plot_tree(self, show_classes: bool=True, compact: bool=False):
        """
        Description
        --------------
        Plot the Decision Tree.
        
        Parameters
        --------------
        show_classes : Boolean, whether to show the predicted classes or not.
        compact      : Boolean, whether to show a compact representation of the Decision Tree.
                       Only useful for the non-binary attributes case.
        
        Returns
        --------------
        nltk tree object, visualize the optimal Decision Tree.
        """

        return Tree.fromstring(self.build_string(show_classes, compact))