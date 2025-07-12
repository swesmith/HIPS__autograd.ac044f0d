from functools import partial

import scipy.linalg

import autograd.numpy as anp
from autograd.extend import defjvp, defjvp_argnums, defvjp, defvjp_argnums
from autograd.numpy.numpy_wrapper import wrap_namespace

wrap_namespace(scipy.linalg.__dict__, globals())  # populates module namespace


def _vjp_sqrtm(ans, A, disp=True, blocksize=64):
    assert disp, "sqrtm vjp not implemented for disp=False"
    ans_transp = anp.transpose(ans)

    def vjp(g):
        return anp.real(solve_sylvester(ans_transp, ans_transp, g))

    return vjp


defvjp(sqrtm, _vjp_sqrtm)


def _flip(a, trans):
    if anp.iscomplexobj(a):
        return "H" if trans in ("N", 0) else "N"
    else:
        return "T" if trans in ("N", 0) else "N"


def grad_solve_triangular(ans, a, b, trans=0, lower=False, **kwargs):
    tri = anp.tril if (lower ^ (_flip(a, trans) == "N")) else anp.triu
    transpose = lambda x: x if _flip(a, trans) != "N" else x.T
    al2d = lambda x: x if x.ndim > 1 else x[..., None]

    def vjp(g):
        v = al2d(solve_triangular(a, g, trans=_flip(a, trans), lower=lower))
        return -transpose(tri(anp.dot(v, al2d(ans).T)))

    return vjp


defvjp(
    solve_triangular,
    grad_solve_triangular,
    lambda ans, a, b, trans=0, lower=False, **kwargs: lambda g: solve_triangular(
        a, g, trans=_flip(a, trans), lower=lower
    ),
)


def grad_solve_banded(argnum, ans, l_and_u, a, b):
    """Computes the gradient of solve_banded with respect to a or b.
    
    Args:
        argnum: 1 for gradient w.r.t. a, 2 for gradient w.r.t. b
        ans: The result of solve_banded(l_and_u, a, b)
        l_and_u: A tuple (l, u) representing the number of lower and upper diagonals
        a: The banded matrix
        b: The right-hand side vector or matrix
    
    Returns:
        A function that computes the vector-Jacobian product
    """
    if argnum == 1:
        # Gradient with respect to the banded matrix a
        def vjp(g):
            # Solve the transposed system
            x = solve_banded(l_and_u, a, g)
            
            # Initialize the gradient array with zeros
            l, u = l_and_u
            grad_a = anp.zeros_like(a)
            
            # Handle vector b case
            b_is_vector = b.ndim == 1 or (b.ndim == 2 and b.shape[1] == 1)
            ans_is_vector = ans.ndim == 1 or (ans.ndim == 2 and ans.shape[1] == 1)
            
            if b_is_vector and ans_is_vector:
                # Reshape for proper broadcasting
                x_col = x.reshape(-1, 1) if x.ndim == 1 else x
                ans_row = ans.reshape(1, -1) if ans.ndim == 1 else ans.T
                
                # Compute outer product and place in banded format
                n = ans.shape[0]
                for i in range(n):
                    for j in range(max(0, i-l), min(n, i+u+1)):
                        band_idx = u + i - j
                        if 0 <= band_idx < a.shape[0]:
                            grad_a[band_idx, j] -= x_col[i, 0] * ans_row[0, j]
            else:
                # Handle matrix b case
                x_2d = x if x.ndim == 2 else x[:, None]
                ans_2d = ans if ans.ndim == 2 else ans[:, None]
                
                # Compute the gradient for each column
                n = ans_2d.shape[0]
                for k in range(ans_2d.shape[1]):
                    for i in range(n):
                        for j in range(max(0, i-l), min(n, i+u+1)):
                            band_idx = u + i - j
                            if 0 <= band_idx < a.shape[0]:
                                grad_a[band_idx, j] -= x_2d[i, k] * ans_2d[j, k]
            
            return grad_a
        
        return vjp
    
    elif argnum == 2:
        # Gradient with respect to the right-hand side b
        def vjp(g):
            # For the right-hand side, we just need to solve the system with g
            return solve_banded(l_and_u, a, g)
        
        return vjp
    
    else:
        raise ValueError(f"Invalid argnum: {argnum}. Expected 1 or 2.")

defvjp(solve_banded, partial(grad_solve_banded, 1), partial(grad_solve_banded, 2), argnums=[1, 2])


def _jvp_sqrtm(dA, ans, A, disp=True, blocksize=64):
    assert disp, "sqrtm jvp not implemented for disp=False"
    return solve_sylvester(ans, ans, dA)


defjvp(sqrtm, _jvp_sqrtm)


def _jvp_sylvester(argnums, dms, ans, args, _):
    a, b, q = args
    if 0 in argnums:
        da = dms[0]
        db = dms[1] if 1 in argnums else 0
    else:
        da = 0
        db = dms[0] if 1 in argnums else 0
    dq = dms[-1] if 2 in argnums else 0
    rhs = dq - anp.dot(da, ans) - anp.dot(ans, db)
    return solve_sylvester(a, b, rhs)


defjvp_argnums(solve_sylvester, _jvp_sylvester)


def _vjp_sylvester(argnums, ans, args, _):
    a, b, q = args

    def vjp(g):
        vjps = []
        q_vjp = solve_sylvester(anp.transpose(a), anp.transpose(b), g)
        if 0 in argnums:
            vjps.append(-anp.dot(q_vjp, anp.transpose(ans)))
        if 1 in argnums:
            vjps.append(-anp.dot(anp.transpose(ans), q_vjp))
        if 2 in argnums:
            vjps.append(q_vjp)
        return tuple(vjps)

    return vjp


defvjp_argnums(solve_sylvester, _vjp_sylvester)
