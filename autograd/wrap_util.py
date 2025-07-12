from .util import subvals


def unary_to_nary(unary_operator):
    @wraps(unary_operator)
    def nary_operator(fun, argnum=0, *nary_op_args, **nary_op_kwargs):
        assert type(argnum) in (int, tuple, list), argnum

        @wrap_nary_f(fun, unary_operator, argnum)
        def nary_f(*args, **kwargs):
            """TODO: Implement this function"""
            if isinstance(argnum, int):
                argnum_tuple = (argnum,)
            else:
                argnum_tuple = argnum
    
            def apply_operator(i, x):
                new_args = subvals(args, [(i, x)])
                return fun(*new_args, **kwargs)
    
            if len(argnum_tuple) == 1:
                i = argnum_tuple[0]
                return unary_operator(lambda x: apply_operator(i, x))(*args[i], *nary_op_args, **nary_op_kwargs)
            else:
                return tuple(unary_operator(lambda x: apply_operator(i, x))(*args[i], *nary_op_args, **nary_op_kwargs)
                            for i in argnum_tuple)
        return nary_f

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
