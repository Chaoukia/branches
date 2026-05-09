from core import SearchNode


def build_string_node(
        branch: SearchNode, 
        show_classes: bool, 
        attributes_categories: dict
    ) -> str:
    """
    Description
    --------------
    Build string representation (with parentheses) of the optimal subtree rooted at branch.
    
    Parameters
    --------------
    branch       : Branch, the branch from which we want to build the optimal subtree.
    show_classes : Boolean, whether to show the predicted classes or not.
    attributes_categories : Dictionary mapping attributes to their number of categories.
    
    Returns
    --------------
    String representation of the optimal subtree rooted at branch.
    """
    
    string = ""
    if (branch.terminal) or (not branch.children) or (branch.optimal_attribute is None):
        if show_classes:
            return f"Y={branch.pred} "

        else:
            return ""
    
    optimal_children = branch.children[branch.optimal_attribute]
    for category in range(attributes_categories[branch.optimal_attribute]):
        child = optimal_children[category]
        string = f"{string}(X_{branch.optimal_attribute}={category} {build_string_node(child, show_classes)}) "

    return string


def build_string_node_compact(
        branch: SearchNode, 
        show_classes: bool, 
        attributes_categories: dict
    ) -> str:
    """
    Description
    --------------
    Build a compact string representation (with parentheses) of the optimal subtree rooted at branch.
    
    Parameters
    --------------
    branch       : Branch, the branch from which we want to build the optimal subtree.
    show_classes : Boolean, whether to show the predicted classes or not.
    attributes_categories : Dictionary mapping attributes to their number of categories.
    
    Returns
    --------------
    String representation of the optimal subtree rooted at branch.
    """

    string = ""
    if (branch.terminal) or (not branch.children) or (branch.optimal_attribute is None):
        if show_classes:
            # return 'Y=' + str(branch.pred) + ' '
            return f"Y={branch.pred} "

        else:
            return ""

    dict_subtrees = {}
    for category in range(attributes_categories[branch.optimal_attribute]):
        child = branch.children[branch.optimal_attribute][category]
        dict_subtrees[category] = build_string_node_compact(child, show_classes)

    while dict_subtrees:
        categories_string = ""
        category = list(dict_subtrees.keys())[0]
        categories_string = f"{categories_string}{category}"
        subtree_category = dict_subtrees[category]
        dict_subtrees.pop(category)
        for category_ in list(dict_subtrees.keys()):
            if dict_subtrees[category_] == subtree_category:
                categories_string = f"{categories_string},{category_}"
                dict_subtrees.pop(category_)

        string = f"{string}(X_{branch.optimal_attribute})={{{categories_string}}} {subtree_category}) "

    return string