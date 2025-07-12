from .util import subvals


def unary_to_nary(unary_operator):
    @wraps(unary_operator)
    def nary_operator(fun, argnum=0, *nary_op_args, **nary_op_kwargs):
        """TODO: Implement this function"""
        if isinstance(argnum, int):
            argnum = [argnum]
        def nary_op_wrapper(*args, **kwargs):
            @wraps(fun)
            def unary_operator_wrapper(x):
                return unary_operator(lambda x: fun(*subvals(args, [(i, x)])[0], **kwargs), *nary_op_args, **nary_op_kwargs)
        
            if len(argnum) == 1:
                return unary_operator_wrapper(args[argnum[0]])
            else:
                return tuple(unary_operator_wrapper(args[i]) for i in argnum)
    
        return wrap_nary_f(fun, unary_operator, argnum)(nary_op_wrapper)
    return nary_operator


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
