from functools import partial

import numpy as npo  # original numpy
from numpy.lib.stride_tricks import as_strided

import autograd.numpy as np
from autograd.extend import defvjp, primitive


@primitive
def convolve(A, B, axes=None, dot_axes=[(), ()], mode="full"):
    assert mode in ["valid", "full"], f"Mode {mode} not yet implemented"
    if axes is None:
        axes = [list(range(A.ndim)), list(range(A.ndim))]
    wrong_order = any([B.shape[ax_B] < A.shape[ax_A] for ax_A, ax_B in zip(*axes)])
    if wrong_order:
        if mode == "valid" and not all([B.shape[ax_B] <= A.shape[ax_A] for ax_A, ax_B in zip(*axes)]):
            raise Exception("One array must be larger than the other along all convolved dimensions")
        elif mode != "full" or B.size <= A.size:  # Tie breaker
            i1 = B.ndim - len(dot_axes[1]) - len(axes[1])  # B ignore
            i2 = i1 + A.ndim - len(dot_axes[0]) - len(axes[0])  # A ignore
            i3 = i2 + len(axes[0])
            ignore_B = list(range(i1))
            ignore_A = list(range(i1, i2))
            conv = list(range(i2, i3))
            return convolve(B, A, axes=axes[::-1], dot_axes=dot_axes[::-1], mode=mode).transpose(
                ignore_A + ignore_B + conv
            )

    if mode == "full":
        B = pad_to_full(B, A, axes[::-1])
    B_view_shape = list(B.shape)
    B_view_strides = list(B.strides)
    flipped_idxs = [slice(None)] * A.ndim
    for ax_A, ax_B in zip(*axes):
        B_view_shape.append(abs(B.shape[ax_B] - A.shape[ax_A]) + 1)
        B_view_strides.append(B.strides[ax_B])
        B_view_shape[ax_B] = A.shape[ax_A]
        flipped_idxs[ax_A] = slice(None, None, -1)
    B_view = as_strided(B, B_view_shape, B_view_strides)
    A_view = A[tuple(flipped_idxs)]
    all_axes = [list(axes[i]) + list(dot_axes[i]) for i in [0, 1]]
    return einsum_tensordot(A_view, B_view, all_axes)


def einsum_tensordot(A, B, axes, reverse=False):
    # Does tensor dot product using einsum, which shouldn't require a copy.
    A_axnums = list(range(A.ndim))
    B_axnums = list(range(A.ndim, A.ndim + B.ndim))
    sum_axnum = A.ndim + B.ndim
    for i_sum, (i_A, i_B) in enumerate(zip(*axes)):
        A_axnums[i_A] = sum_axnum + i_sum
        B_axnums[i_B] = sum_axnum + i_sum
    return npo.einsum(A, A_axnums, B, B_axnums)


def pad_to_full(A, B, axes):
    A_pad = [(0, 0)] * A.ndim
    for ax_A, ax_B in zip(*axes):
        A_pad[ax_A] = (B.shape[ax_B] - 1,) * 2
    return npo.pad(A, A_pad, mode="constant")


def parse_axes(A_shape, B_shape, conv_axes, dot_axes, mode):
    """
    Parse and organize axes for convolution operations.
    
    Parameters:
    -----------
    A_shape : tuple
        Shape of the first input array A
    B_shape : tuple
        Shape of the second input array B
    conv_axes : list or None
        List of axes to convolve over, or None to use default
    dot_axes : list
        List of axes to perform dot product over
    mode : str
        Convolution mode ('full', 'valid', etc.)
        
    Returns:
    --------
    dict
        Dictionary containing organized axes information
    """
    A_ndim, B_ndim = len(A_shape), len(B_shape)
    
    # Default: convolve over all axes
    if conv_axes is None:
        conv_axes = [list(range(A_ndim)), list(range(B_ndim))]
    
    # Extract axes information
    A_conv_axes, B_conv_axes = conv_axes
    A_dot_axes, B_dot_axes = dot_axes
    
    # Identify ignored axes (those not used in conv or dot)
    A_all_axes = set(range(A_ndim))
    B_all_axes = set(range(B_ndim))
    
    A_ignore_axes = sorted(A_all_axes - set(A_conv_axes) - set(A_dot_axes))
    B_ignore_axes = sorted(B_all_axes - set(B_conv_axes) - set(B_dot_axes))
    
    # Calculate output shape
    out_shape = []
    out_conv_shape = []
    for ax_A, ax_B in zip(A_conv_axes, B_conv_axes):
        size = compute_conv_size(A_shape[ax_A], B_shape[ax_B], mode)
        out_shape.append(size)
        out_conv_shape.append(size)
    
    # Add ignored dimensions to output shape
    for ax in A_ignore_axes:
        out_shape.append(A_shape[ax])
    for ax in B_ignore_axes:
        out_shape.append(B_shape[ax])
    
    # Add dot dimensions to output shape (should be the same for both A and B)
    for ax_A, ax_B in zip(A_dot_axes, B_dot_axes):
        assert A_shape[ax_A] == B_shape[ax_B], "Dot axes must have matching dimensions"
    
    # Organize shapes for each array
    A_shapes = {
        "conv": [A_shape[i] for i in A_conv_axes],
        "dot": [A_shape[i] for i in A_dot_axes],
        "ignore": [A_shape[i] for i in A_ignore_axes]
    }
    
    B_shapes = {
        "conv": [B_shape[i] for i in B_conv_axes],
        "dot": [B_shape[i] for i in B_dot_axes],
        "ignore": [B_shape[i] for i in B_ignore_axes]
    }
    
    # Output shape organization
    out_ignore_A = list(range(len(out_conv_shape), len(out_conv_shape) + len(A_ignore_axes)))
    out_ignore_B = list(range(len(out_conv_shape) + len(A_ignore_axes), 
                              len(out_conv_shape) + len(A_ignore_axes) + len(B_ignore_axes)))
    
    # Construct the final axes dictionary
    axes = {
        "A": {
            "conv": A_conv_axes,
            "dot": A_dot_axes,
            "ignore": A_ignore_axes
        },
        "B": {
            "conv": B_conv_axes,
            "dot": B_dot_axes,
            "ignore": B_ignore_axes
        },
        "out": {
            "conv": list(range(len(out_conv_shape))),
            "ignore_A": out_ignore_A,
            "ignore_B": out_ignore_B
        },
        "shapes": {
            "A": A_shapes,
            "B": B_shapes,
            "out": out_shape
        }
    }
    
    return axes, {"A": A_shapes, "B": B_shapes}

def compute_conv_size(A_size, B_size, mode):
    if mode == "full":
        return A_size + B_size - 1
    elif mode == "same":
        return A_size
    elif mode == "valid":
        return abs(A_size - B_size) + 1
    else:
        raise Exception(f"Mode {mode} not recognized")


def flipped_idxs(ndim, axes):
    new_idxs = [slice(None)] * ndim
    for ax in axes:
        new_idxs[ax] = slice(None, None, -1)
    return tuple(new_idxs)


def grad_convolve(argnum, ans, A, B, axes=None, dot_axes=[(), ()], mode="full"):
    assert mode in ["valid", "full"], f"Grad for mode {mode} not yet implemented"
    axes, shapes = parse_axes(A.shape, B.shape, axes, dot_axes, mode)
    if argnum == 0:
        X, Y = A, B
        _X_, _Y_ = "A", "B"
        ignore_Y = "ignore_B"
    elif argnum == 1:
        X, Y = B, A
        _X_, _Y_ = "B", "A"
        ignore_Y = "ignore_A"
    else:
        raise NotImplementedError(f"Can't take grad of convolve w.r.t. arg {argnum}")

    if mode == "full":
        new_mode = "valid"
    else:
        if any([x_size > y_size for x_size, y_size in zip(shapes[_X_]["conv"], shapes[_Y_]["conv"])]):
            new_mode = "full"
        else:
            new_mode = "valid"

    def vjp(g):
        result = convolve(
            g,
            Y[flipped_idxs(Y.ndim, axes[_Y_]["conv"])],
            axes=[axes["out"]["conv"], axes[_Y_]["conv"]],
            dot_axes=[axes["out"][ignore_Y], axes[_Y_]["ignore"]],
            mode=new_mode,
        )
        new_order = npo.argsort(axes[_X_]["ignore"] + axes[_X_]["dot"] + axes[_X_]["conv"])
        return np.transpose(result, new_order)

    return vjp


defvjp(convolve, partial(grad_convolve, 0), partial(grad_convolve, 1))
