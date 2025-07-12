from .util import subvals


def unary_to_nary(unary_operator):
    """Transform a unary operator into an operator that can be applied to a specific
    argument of a function.
    
    Args:
        unary_operator: A function that takes a single argument and returns a value.
        
    Returns:
        A function that takes a function and an argument index, and returns a new function
        that applies the unary operator to that argument of the original function.
    """
    def make_nary(f, argnum):
        @wrap_nary_f(f, unary_operator, argnum)
        def nary_operator(*args, **kwargs):
            args_list = list(args)
            if argnum < len(args):
                # Apply the unary operator to the specified positional argument
                return subvals(args, [(argnum, unary_operator(args[argnum]))])[0]
            else:
                # The argument might be in kwargs
                return f(*args, **kwargs)
        return nary_operator
    return make_nary

def wraps(fun, namestr="{fun}", docstr="{doc}", **kwargs):
    def _wraps(f):
        try:
            f.__name__ = namestr.format(fun=get_name(fun), **kwargs)
            f.__doc__ = docstr.format(fun=get_name(fun), doc=get_doc(fun), **kwargs)
        except BaseException:
            pass
        finally:
            return f

    return _wraps


def wrap_nary_f(fun, op, argnum):
    namestr = "{op}_of_{fun}_wrt_argnum_{argnum}"
    docstr = """\
    {op} of function {fun} with respect to argument number {argnum}. Takes the
    same arguments as {fun} but returns the {op}.
    """
    return wraps(fun, namestr, docstr, op=get_name(op), argnum=argnum)


get_name = lambda f: getattr(f, "__name__", "[unknown name]")
get_doc = lambda f: getattr(f, "__doc__", "")
