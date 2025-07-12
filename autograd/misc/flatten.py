"""
Handy functions for flattening nested containers containing numpy
arrays. The main purpose is to make examples and optimizers simpler.
"""

import autograd.numpy as np
from autograd import make_vjp
from autograd.builtins import type


def flatten(value):
    """Flattens any nesting of tuples, lists, or dicts, with numpy arrays or
    scalars inside. Returns 1D numpy array and an unflatten function.
    Doesn't preserve mixed numeric types (e.g. floats and ints). Assumes dict
    keys are sortable."""
    unflatten, flat_value = make_vjp(_flatten)(value)
    return flat_value, unflatten


def _flatten(value):
    """TODO: Implement this function"""
    if isinstance(value, np.ndarray):
        return value.ravel()
    elif isinstance(value, (list, tuple)):
        return _concatenate([_flatten(v) for v in value])
    elif isinstance(value, dict):
        return _concatenate([_flatten(value[k]) for k in sorted(value.keys())])
    elif np.isscalar(value):
        return np.array([value])
    else:
        raise TypeError(f"Cannot flatten type {type(value)}")

def _concatenate(lst):
    lst = list(lst)
    return np.concatenate(lst) if lst else np.array([])


def flatten_func(func, example):
    _ex, unflatten = flatten(example)
    _func = lambda _x, *args: flatten(func(unflatten(_x), *args))[0]
    return _func, unflatten, _ex
