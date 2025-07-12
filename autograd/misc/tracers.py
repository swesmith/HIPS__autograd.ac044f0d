from functools import partial
from itertools import repeat

from autograd.tracer import Node, trace
from autograd.util import subvals, toposort
from autograd.wrap_util import wraps


class ConstGraphNode(Node):
    __slots__ = ["parents", "partial_fun"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        args = subvals(args, zip(parent_argnums, repeat(None)))

        def partial_fun(partial_args):
            return fun(*subvals(args, zip(parent_argnums, partial_args)), **kwargs)

        self.parents = parents
        self.partial_fun = partial_fun

    def initialize_root(self):
        self.parents = []


def const_graph_unary(fun):
    """Creates a version of `fun` that uses a fixed computational graph.
    
    The returned function caches the computational graph built on the first call,
    and reuses it for subsequent calls, which can be more efficient.
    """
    cache = {}
    
    @wraps(fun)
    def cached_fun(args):
        # Check if we've already traced this function with the same number of arguments
        n_args = len(args)
        if n_args not in cache:
            # First time seeing this number of arguments, need to trace the function
            start_node = ConstGraphNode.new_root()
            end_value, end_node = trace(start_node, fun, args)
            
            # Sort nodes in topological order for efficient evaluation
            nodes = toposort(end_node)
            
            # Cache the graph information
            cache[n_args] = (nodes, end_node)
        
        # Retrieve cached graph
        nodes, end_node = cache[n_args]
        
        # Evaluate the function using the cached graph
        for node in nodes:
            if node.parents:
                parent_values = [parent.value for parent in node.parents]
                node.value = node.partial_fun(parent_values)
        
        return end_node.value
    
    return cached_fun

def const_graph(fun, *args, **kwargs):
    partial_fun = partial(fun, *args, **kwargs)
    unary_fun = lambda args: partial_fun(*args)
    maybe_cached_unary_fun = const_graph_unary(unary_fun)

    @wraps(fun)
    def _fun(*args):
        return maybe_cached_unary_fun(args)

    return _fun


class FullGraphNode(Node):
    __slots__ = ["value", "recipe"]

    def __init__(self, value, fun, args, kwargs, parent_argnums, parents):
        self.value = value
        self.recipe = (fun, args, kwargs, zip(parent_argnums, parents))

    def initialize_root(self):
        self.value = None
        self.recipe = (lambda x: x, (), {}, [])


def full_graph(fun, *args, **kwargs):
    unary_fun = lambda args: fun(*args, **kwargs)
    start_node = FullGraphNode.new_root()
    end_value, end_node = trace(start_node, unary_fun, args)
    return end_node
