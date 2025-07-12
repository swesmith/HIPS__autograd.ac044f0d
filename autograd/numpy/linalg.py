from functools import partial

import numpy.linalg as npla

from autograd.extend import defjvp, defvjp

from . import numpy_wrapper as anp
from .numpy_wrapper import wrap_namespace

wrap_namespace(npla.__dict__, globals())

# Some formulas are from
# "An extended collection of matrix derivative results
#  for forward and reverse mode algorithmic differentiation"
# by Mike Giles
# https://people.maths.ox.ac.uk/gilesm/files/NA-08-01.pdf


# transpose by swapping last two dimensions
def T(x):
    return anp.swapaxes(x, -1, -2)


_dot = partial(anp.einsum, "...ij,...jk->...ik")

# batched diag
_diag = lambda a: anp.eye(a.shape[-1]) * a


# batched diagonal, similar to matrix_diag in tensorflow
def _matrix_diag(a):
    reps = anp.array(a.shape)
    reps[:-1] = 1
    reps[-1] = a.shape[-1]
    newshape = list(a.shape) + [a.shape[-1]]
    return _diag(anp.tile(a, reps).reshape(newshape))


# add two dimensions to the end of x
def add2d(x):
    return anp.reshape(x, anp.shape(x) + (1, 1))


defvjp(det, lambda ans, x: lambda g: add2d(g) * add2d(ans) * T(inv(x)))
defvjp(slogdet, lambda ans, x: lambda g: add2d(g[1]) * T(inv(x)))


def grad_inv(ans, x):
    return lambda g: -_dot(_dot(T(ans), g), T(ans))


defvjp(inv, grad_inv)


def grad_pinv(ans, x):
    # https://mathoverflow.net/questions/25778/analytical-formula-for-numerical-derivative-of-the-matrix-pseudo-inverse
    return lambda g: T(
        -_dot(_dot(ans, T(g)), ans)
        + _dot(_dot(_dot(ans, T(ans)), g), anp.eye(x.shape[-2]) - _dot(x, ans))
        + _dot(_dot(_dot(anp.eye(ans.shape[-2]) - _dot(ans, x), g), T(ans)), ans)
    )


defvjp(pinv, grad_pinv)


def grad_solve(argnum, ans, a, b):
    updim = lambda x: x if x.ndim == a.ndim else x[..., None]
    if argnum == 0:
        return lambda g: -_dot(updim(solve(T(a), g)), T(updim(ans)))
    else:
        return lambda g: solve(T(a), g)


defvjp(solve, partial(grad_solve, 0), partial(grad_solve, 1))


def norm_vjp(ans, x, ord=None, axis=None):
    def check_implemented():
        matrix_norm = (x.ndim == 2 and axis is None) or isinstance(axis, tuple)

        if matrix_norm:
            if not (ord is None or ord == "fro" or ord == "nuc"):
                raise NotImplementedError("Gradient of matrix norm not implemented for ord={}".format(ord))
        elif not (ord is None or ord > 1):
            raise NotImplementedError("Gradient of norm not implemented for ord={}".format(ord))

    if axis is None:
        expand = lambda a: a
    elif isinstance(axis, tuple):
        row_axis, col_axis = axis
        if row_axis > col_axis:
            row_axis = row_axis - 1
        expand = lambda a: anp.expand_dims(anp.expand_dims(a, row_axis), col_axis)
    else:
        expand = lambda a: anp.expand_dims(a, axis=axis)

    if ord == "nuc":
        if axis is None:
            roll = lambda a: a
            unroll = lambda a: a
        else:
            row_axis, col_axis = axis
            if row_axis > col_axis:
                row_axis = row_axis - 1
            # Roll matrix axes to the back
            roll = lambda a: anp.rollaxis(anp.rollaxis(a, col_axis, a.ndim), row_axis, a.ndim - 1)
            # Roll matrix axes to their original position
            unroll = lambda a: anp.rollaxis(anp.rollaxis(a, a.ndim - 2, row_axis), a.ndim - 1, col_axis)

    check_implemented()

    def vjp(g):
        if ord in (None, 2, "fro"):
            return expand(g / ans) * x
        elif ord == "nuc":
            x_rolled = roll(x)
            u, s, vt = svd(x_rolled, full_matrices=False)
            uvt_rolled = _dot(u, vt)
            # Roll the matrix axes back to their correct positions
            uvt = unroll(uvt_rolled)
            g = expand(g)
            return g * uvt
        else:
            # see https://en.wikipedia.org/wiki/Norm_(mathematics)#p-norm
            return expand(g / ans ** (ord - 1)) * x * anp.abs(x) ** (ord - 2)

    return vjp


defvjp(norm, norm_vjp)


def norm_jvp(g, ans, x, ord=None, axis=None):
    def check_implemented():
        matrix_norm = (x.ndim == 2 and axis is None) or isinstance(axis, tuple)

        if matrix_norm:
            if not (ord is None or ord == "fro" or ord == "nuc"):
                raise NotImplementedError("Gradient of matrix norm not implemented for ord={}".format(ord))
        elif not (ord is None or ord > 1):
            raise NotImplementedError("Gradient of norm not implemented for ord={}".format(ord))

    if axis is None:
        contract = lambda a: anp.sum(a)
    else:
        contract = partial(anp.sum, axis=axis)

    if ord == "nuc":
        if axis is None:
            roll = lambda a: a
            unroll = lambda a: a
        else:
            row_axis, col_axis = axis
            if row_axis > col_axis:
                row_axis = row_axis - 1
            # Roll matrix axes to the back
            roll = lambda a: anp.rollaxis(anp.rollaxis(a, col_axis, a.ndim), row_axis, a.ndim - 1)
            # Roll matrix axes to their original position
            unroll = lambda a: anp.rollaxis(anp.rollaxis(a, a.ndim - 2, row_axis), a.ndim - 1, col_axis)

    check_implemented()
    if ord in (None, 2, "fro"):
        return contract(g * x) / ans
    elif ord == "nuc":
        x_rolled = roll(x)
        u, s, vt = svd(x_rolled, full_matrices=False)
        uvt_rolled = _dot(u, vt)
        # Roll the matrix axes back to their correct positions
        uvt = unroll(uvt_rolled)
        return contract(g * uvt)
    else:
        # see https://en.wikipedia.org/wiki/Norm_(mathematics)#p-norm
        return contract(g * x * anp.abs(x) ** (ord - 2)) / ans ** (ord - 1)


defjvp(norm, norm_jvp)


def grad_eigh(ans, x, UPLO="L"):
    """Gradient for eigenvalues and vectors of a symmetric matrix."""
    N = x.shape[-1]
    w, v = ans  # Eigenvalues, eigenvectors.
    vc = anp.conj(v)

    def vjp(g):
        wg, vg = g  # Gradient w.r.t. eigenvalues, eigenvectors.
        w_repeated = anp.repeat(w[..., anp.newaxis], N, axis=-1)

        # Eigenvalue part
        vjp_temp = _dot(vc * wg[..., anp.newaxis, :], T(v))

        # Add eigenvector part only if non-zero backward signal is present.
        # This can avoid NaN results for degenerate cases if the function depends
        # on the eigenvalues only.
        if anp.any(vg):
            off_diag = anp.ones((N, N)) - anp.eye(N)
            F = off_diag / (T(w_repeated) - w_repeated + anp.eye(N))
            vjp_temp += _dot(_dot(vc, F * _dot(T(v), vg)), T(v))

        # eigh always uses only the lower or the upper part of the matrix
        # we also have to make sure broadcasting works
        reps = anp.array(x.shape)
        reps[-2:] = 1

        if UPLO == "L":
            tri = anp.tile(anp.tril(anp.ones(N), -1), reps)
        elif UPLO == "U":
            tri = anp.tile(anp.triu(anp.ones(N), 1), reps)

        return anp.real(vjp_temp) * anp.eye(vjp_temp.shape[-1]) + (vjp_temp + anp.conj(T(vjp_temp))) * tri

    return vjp


defvjp(eigh, grad_eigh)


# https://arxiv.org/pdf/1701.00392.pdf Eq(4.77)
# Note the formula from Sec3.1 in https://people.maths.ox.ac.uk/gilesm/files/NA-08-01.pdf is incomplete
def grad_eig(ans, x):
    """Gradient of a general square (complex valued) matrix"""
    e, u = ans  # eigenvalues as 1d array, eigenvectors in columns
    n = e.shape[-1]

    def vjp(g):
        ge, gu = g
        ge = _matrix_diag(ge)
        f = 1 / (e[..., anp.newaxis, :] - e[..., :, anp.newaxis] + 1.0e-20)
        f -= _diag(f)
        ut = anp.swapaxes(u, -1, -2)
        r1 = f * _dot(ut, gu)
        r2 = -f * (_dot(_dot(ut, anp.conj(u)), anp.real(_dot(ut, gu)) * anp.eye(n)))
        r = _dot(_dot(inv(ut), ge + r1 + r2), ut)
        if not anp.iscomplexobj(x):
            r = anp.real(r)
            # the derivative is still complex for real input (imaginary delta is allowed), real output
            # but the derivative should be real in real input case when imaginary delta is forbidden
        return r

    return vjp


defvjp(eig, grad_eig)


def grad_cholesky(L, A):
    # Based on Iain Murray's note http://arxiv.org/abs/1602.07527
    # scipy's dtrtrs wrapper, solve_triangular, doesn't broadcast along leading
    # dimensions, so we just call a generic LU solve instead of directly using
    # backsubstitution (also, we factor twice...)
    solve_trans = lambda a, b: solve(T(a), b)
    phi = lambda X: anp.tril(X) / (1.0 + anp.eye(X.shape[-1]))

    def conjugate_solve(L, X):
        # X -> L^{-T} X L^{-1}
        return solve_trans(L, T(solve_trans(L, T(X))))

    def vjp(g):
        S = conjugate_solve(L, phi(anp.einsum("...ki,...kj->...ij", L, g)))
        return (S + T(S)) / 2.0

    return vjp


defvjp(cholesky, grad_cholesky)


# https://j-towns.github.io/papers/svd-derivative.pdf
# https://arxiv.org/abs/1909.02659
def grad_svd(usv_, a, full_matrices=True, compute_uv=True):
    """Gradient for singular value decomposition."""
    if not compute_uv:
        s = usv_
        return lambda g: _dot(_dot(svd_backward(g[..., anp.newaxis], anp.zeros_like(g[..., anp.newaxis]), 
                                              anp.zeros_like(g[..., anp.newaxis]), s, full_matrices), 
                                 anp.ones_like(a)), anp.ones_like(a).swapaxes(-1, -2))
    
    u, s, vt = usv_
    m, n = a.shape[-2:]
    k = s.shape[-1]
    
    def vjp(g):
        gu, gs, gvt = g
        
        # Handle case where gradients are None
        if gu is None:
            gu = anp.zeros_like(u)
        if gs is None:
            gs = anp.zeros_like(s)
        if gvt is None:
            gvt = anp.zeros_like(vt)
            
        # Compute F matrix (for singular value interactions)
        s_mat = s[..., anp.newaxis]
        s_squared_diff = s_mat.T**2 - s_mat**2
        # Add a small epsilon to avoid division by zero
        F = anp.where(anp.abs(s_squared_diff) > 1e-10,
                      1. / s_squared_diff,
                      0.)
        F = F - anp.eye(k) * F  # Zero out diagonal
        
        # Compute gradient for singular values
        ds = gs
        
        # Compute gradients for U and V
        if full_matrices and (m > k or n > k):
            # For full matrices, we need to handle the extra dimensions
            gu_padded = anp.zeros_like(u) if gu is None else gu
            gvt_padded = anp.zeros_like(vt) if gvt is None else gvt
            
            # Extract the parts corresponding to singular values
            gu_relevant = gu_padded[..., :, :k]
            gvt_relevant = gvt_padded[..., :k, :]
            
            # Compute terms for the gradient
            t1 = _dot(gu_relevant, _diag(s))
            t2 = _dot(_diag(s), gvt_relevant)
            t3 = _dot(u[..., :, :k], _dot(F * _dot(T(u[..., :, :k]), gu_relevant), _diag(s)))
            t4 = _dot(_diag(s), _dot(F * _dot(gvt_relevant, T(vt[..., :k, :])), vt[..., :k, :]))
            
            # Combine terms
            da = t1 + t2 + t3 + t4
            
            # Add contribution from singular values
            da = da + _dot(_dot(u[..., :, :k], _matrix_diag(ds)), vt[..., :k, :])
        else:
            # For truncated SVD or when k = min(m, n)
            t1 = _dot(gu, _diag(s))
            t2 = _dot(_diag(s), gvt)
            t3 = _dot(u, _dot(F * _dot(T(u), gu), _diag(s)))
            t4 = _dot(_diag(s), _dot(F * _dot(gvt, T(vt)), vt))
            
            # Combine terms
            da = t1 + t2 + t3 + t4
            
            # Add contribution from singular values
            da = da + _dot(_dot(u, _matrix_diag(ds)), vt)
        
        return da
    
    return vjp

defvjp(svd, grad_svd)
