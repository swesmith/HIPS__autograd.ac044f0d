from functools import partial

import numpy as npo  # original numpy
from numpy.lib.stride_tricks import as_strided

import autograd.numpy as np
from autograd.extend import defvjp, primitive


@primitive
def convolve(A, B, axes=None, dot_axes=[(), ()], mode='full'):
    """Convolve tensors A and B along specified axes.
    
    Parameters:
    -----------
    A, B : numpy arrays
        The arrays to convolve
    axes : tuple of tuples, optional
        Axes to convolve over, specified as (A_axes, B_axes)
    dot_axes : tuple of tuples, optional
        Axes to contract over (like tensordot), specified as (A_axes, B_axes)
    mode : {'full', 'valid', 'same'}, optional
        'full' : returns the full convolution
        'valid' : returns only the valid region (no padding)
        'same' : returns an output of the same size as A
        
    Returns:
    --------
    numpy array
        The convolution result
    """
    # Parse axes and shapes
    axes_dict, shapes = parse_axes(A.shape, B.shape, axes, dot_axes, mode)
    
    # Flip B for convolution (correlation vs convolution)
    B_flip = B[flipped_idxs(B.ndim, axes_dict["B"]["conv"])]
    
    # Handle different convolution modes
    if mode == 'full':
        # Pad A to get full convolution
        A_padded = pad_to_full(A, B, (axes_dict["A"]["conv"], axes_dict["B"]["conv"]))
        
        # Prepare output array
        out_shape = tuple(shapes["out"]["ignore_A"]) + tuple(shapes["out"]["ignore_B"]) + tuple(shapes["out"]["conv"])
        result = npo.zeros(out_shape)
        
        # Get strides for sliding window
        A_strides = A_padded.strides
        window_shape = tuple(B.shape[i] for i in axes_dict["B"]["conv"])
        
        # Iterate over all possible positions
        for idx in npo.ndindex(*shapes["out"]["conv"]):
            # Create slices for the current position
            slices = [slice(None)] * A_padded.ndim
            for i, (ax_A, ax_B) in enumerate(zip(axes_dict["A"]["conv"], axes_dict["B"]["conv"])):
                slices[ax_A] = slice(idx[i], idx[i] + B.shape[ax_B])
            
            # Extract window and compute dot product
            window = A_padded[tuple(slices)]
            dot_result = einsum_tensordot(window, B_flip, 
                                         (axes_dict["A"]["dot"], axes_dict["B"]["dot"]))
            
            # Place result in output array
            out_slices = [slice(None)] * len(out_shape)
            for i in range(len(idx)):
                out_slices[i + len(shapes["out"]["ignore_A"]) + len(shapes["out"]["ignore_B"])] = idx[i]
            result[tuple(out_slices)] = dot_result
            
        return result
    
    elif mode == 'valid':
        # Determine which array is larger for valid convolution
        A_larger = all(a_size >= b_size for a_size, b_size in 
                      zip(shapes["A"]["conv"], shapes["B"]["conv"]))
        
        if A_larger:
            # Prepare output array
            out_shape = tuple(shapes["out"]["ignore_A"]) + tuple(shapes["out"]["ignore_B"]) + tuple(shapes["out"]["conv"])
            result = npo.zeros(out_shape)
            
            # Iterate over valid positions
            for idx in npo.ndindex(*shapes["out"]["conv"]):
                # Create slices for the current position
                slices = [slice(None)] * A.ndim
                for i, (ax_A, ax_B) in enumerate(zip(axes_dict["A"]["conv"], axes_dict["B"]["conv"])):
                    slices[ax_A] = slice(idx[i], idx[i] + B.shape[ax_B])
                
                # Extract window and compute dot product
                window = A[tuple(slices)]
                dot_result = einsum_tensordot(window, B_flip, 
                                             (axes_dict["A"]["dot"], axes_dict["B"]["dot"]))
                
                # Place result in output array
                out_slices = [slice(None)] * len(out_shape)
                for i in range(len(idx)):
                    out_slices[i + len(shapes["out"]["ignore_A"]) + len(shapes["out"]["ignore_B"])] = idx[i]
                result[tuple(out_slices)] = dot_result
                
            return result
        else:
            # If B is larger, swap roles and use the same logic
            return convolve(B, A, axes=(axes[1], axes[0]), 
                           dot_axes=(dot_axes[1], dot_axes[0]), mode='valid')
    
    elif mode == 'same':
        # Compute full convolution first
        full_result = convolve(A, B, axes, dot_axes, mode='full')
        
        # Calculate padding to extract 'same' size output
        pad_sizes = []
        for a_size, b_size in zip(shapes["A"]["conv"], shapes["B"]["conv"]):
            pad_size = (b_size - 1) // 2
            pad_sizes.append(pad_size)
        
        # Create slices to extract the 'same' size region
        slices = [slice(None)] * full_result.ndim
        offset = len(shapes["out"]["ignore_A"]) + len(shapes["out"]["ignore_B"])
        for i, pad in enumerate(pad_sizes):
            slices[offset + i] = slice(pad, pad + shapes["A"]["conv"][i])
        
        return full_result[tuple(slices)]
    
    else:
        raise ValueError(f"Mode {mode} not recognized. Use 'full', 'valid', or 'same'.")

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
    A_ndim, B_ndim = len(A_shape), len(B_shape)
    if conv_axes is None:
        conv_axes = (
            tuple(range(A_ndim)),
            tuple(range(A_ndim)),
        )
    axes = {
        "A": {
            "conv": tuple(conv_axes[0]),
            "dot": tuple(dot_axes[0]),
            "ignore": tuple(i for i in range(A_ndim) if i not in conv_axes[0] and i not in dot_axes[0]),
        },
        "B": {
            "conv": tuple(conv_axes[1]),
            "dot": tuple(dot_axes[1]),
            "ignore": tuple(i for i in range(B_ndim) if i not in conv_axes[1] and i not in dot_axes[1]),
        },
    }
    assert len(axes["A"]["dot"]) == len(axes["B"]["dot"])
    assert len(axes["A"]["conv"]) == len(axes["B"]["conv"])
    i1 = len(axes["A"]["ignore"])
    i2 = i1 + len(axes["B"]["ignore"])
    i3 = i2 + len(axes["A"]["conv"])
    axes["out"] = {
        "ignore_A": tuple(range(i1)),
        "ignore_B": tuple(range(i1, i2)),
        "conv": tuple(range(i2, i3)),
    }
    conv_shape = (
        compute_conv_size(A_shape[i], B_shape[j], mode) for i, j in zip(axes["A"]["conv"], axes["B"]["conv"])
    )
    shapes = {
        "A": {s: tuple(A_shape[i] for i in ax) for s, ax in axes["A"].items()},
        "B": {s: tuple(B_shape[i] for i in ax) for s, ax in axes["B"].items()},
    }
    shapes["out"] = {
        "ignore_A": shapes["A"]["ignore"],
        "ignore_B": shapes["B"]["ignore"],
        "conv": conv_shape,
    }
    return axes, shapes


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
