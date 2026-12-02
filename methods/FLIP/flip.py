# Copyright 2026 Hongbo Chen
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import torch
import numpy as np

def first_eigenvalue(X):
    """
    Get the top eigenvalue of a symmetric matrix.
    There are different branches for small and large matrices: for small matrices, 
    all eigenvalues are computed, while for large matrices, the LOBPCG algorithm 
    is used to compute the top eigenvalue.
    """
    if X.shape[0]<800:
        return torch.linalg.eigvalsh(X)[-1]
    else:
        return torch.lobpcg(X, k=1, largest=True, method="ortho")[0]

def first_eigenvector(X, init=None):
    """
    Get the top eigenvector of a symmetric matrix.
    There are different branches for small and large matrices: for small matrices, 
    all eigenvectors are computed, while for large matrices, the LOBPCG algorithm 
    is used to compute the top eigenvector.
    """
    if X.shape[0]<290:
        return torch.linalg.eigh(X)[1][:, -1]
    else:
        # Allows the provided `init` to be the initial solution for the LOBPCG algorithm.
        if init is not None:
            return torch.lobpcg(X, k=1, X=init, largest=True, method="ortho")[1][:, 0]
        else:
            return torch.lobpcg(X, k=1, largest=True, method="ortho")[1][:, 0]

def spectral_norm_sq(X):
    X_sq=X @ X.T if X.shape[1]>=X.shape[0] else X.T @ X
    return first_eigenvalue(X_sq)

def solve_relaxed_subproblem(
    B: torch.Tensor,
    Omega: torch.Tensor,
    s: torch.Tensor,
    eta: float,
    tol: float = 1e-6,
    max_iter: int = 100,
    return_info: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[Dict[str, Any]]]:
    """
    Solve the 1D relaxed subproblem in Algorithm 1.

    Parameters
    ----------
    B : (d, d) symmetric PSD tensor
    Omega : (o, d) tensor
    s : tensor of float
    eta : float in [0, 1)
    tol : float
        Relative stopping tolerance; stops when
        alpha_up - alpha_low <= tol * lambda_max(B).
    max_iter : int
    return_info : bool

    Returns
    -------
    alpha_star : tensor of float
    C_star : (d, d) tensor
    info : optional dict
    """
    if B.ndim != 2 or B.shape[0] != B.shape[1]:
        raise ValueError("B must be a square 2D tensor.")
    if Omega.ndim != 2 or Omega.shape[1] != B.shape[0]:
        raise ValueError("Omega must have shape (o, d) with d = B.shape[0].")
    if not (0.0 <= eta < 1.0):
        raise ValueError("eta must satisfy 0 <= eta < 1.")

    with torch.no_grad():
        device, dtype = B.device, B.dtype
        eps = torch.finfo(dtype).eps

        # Symmetrize B for numerical stability
        B = 0.5 * (B + B.T)
        # eigendecompose once
        lam, V = torch.linalg.eigh(B)
        lam = lam.clamp_min_(0)
        lam_max = lam[-1]

        # Degenerate zero case
        if lam_max == 0.0:
            d = B.shape[0]
            alpha_star = torch.tensor(tol, device=device)
            C_star = 0.25 * alpha_star * torch.eye(d, device=device, dtype=dtype)
            info = {"num_iter": 0, "alpha_low": 0.0, "alpha_up": 0.0} if return_info else None
            return alpha_star, C_star, info

        # Precompute S = Omega V, so that
        # Omega C(alpha) Omega^T = S diag(c(alpha)) S^T.
        S = Omega @ V  # (o, d)

        def _c_and_dc_diag(alpha: torch.Tensor) -> Tuple[torch.Tensor,torch.Tensor]:
            denom = (alpha - lam).clamp_min(eps)
            _c=0.25 * (alpha + lam.square() / denom + lam)
            _dc=0.25 * (1.0 - lam.square() / denom.square())
            return _c, _dc

        def _make_C(alpha: torch.Tensor) -> torch.Tensor:
            c_diag = _c_and_dc_diag(alpha)[0]
            C = (V * c_diag) @ V.T
            return 0.5 * (C + C.T)

        def _pick_subgrad(alpha: torch.Tensor, init=None, return_eigenvector=False) -> torch.Tensor:
            c_diag, dc_diag = _c_and_dc_diag(alpha)

            # Omega C(alpha) Omega^T = S diag(c(alpha)) S^T, shape (o, o)
            G = (S * c_diag) @ S.T
            G = 0.5 * (G + G.T)

            # When o is small, direct eig is often faster/stabler than Lanczos here.
            u = first_eigenvector(G, init=init) # one top eigenvector
            q = S.T @ u

            g1 = eta * s * dc_diag[-1]
            g2 = (1.0 - eta) * torch.dot(q.square(), dc_diag)
            if not return_eigenvector:
                return g1 + g2
            else:
                return g1 + g2, u.unsqueeze(1)

        # Initialization
        alpha_up = 2.0 * lam_max
        g_up = _pick_subgrad(alpha_up)

        if eta > 0.0:
            denom = 1.0 + (1.0 - eta) * s / (eta * s)
            alpha_low = lam_max + lam_max / (denom**(1/2))
            g_low = _pick_subgrad(alpha_low)
        else:
            alpha_low = lam_max
            g_low = None

        num_iter = 0
        stop_scale = tol * lam_max

        # Since the matrix G changes only slightly at each iteration,
        # we use the eigenvector of G from the previous iteration as the initial value
        # to accelerate the computation.
        old_eigenvector=None
        for k in range(max_iter):
            num_iter = k + 1

            if g_low is not None:
                alpha = (alpha_low * g_up - alpha_up * g_low) / (g_up - g_low)
                # Safeguard: if secant step leaves the bracket, fall back to bisection.
                if not (alpha_low < alpha < alpha_up):
                    alpha = 0.5 * (alpha_low + alpha_up)
            else:
                alpha = 0.5 * (alpha_low + alpha_up)

            g , old_eigenvector = _pick_subgrad(alpha, init=old_eigenvector, return_eigenvector=True)

            if g <= 0.0:
                alpha_low = alpha
                g_low = g
            else:
                alpha_up = alpha
                g_up = g

            if (alpha_up - alpha_low) <= stop_scale:
                break

        alpha_star = 0.5 * (alpha_low + alpha_up)
        C_star = _make_C(alpha_star)

        info = None
        if return_info:
            info = {
                "num_iter": num_iter,
                "alpha_low": alpha_low,
                "alpha_up": alpha_up,
                "g_up": g_up,
                "g_low": g_low,
            }

        return alpha_star, C_star, info


def FLIP(
    weights: Sequence[torch.Tensor],
    gemma: float = 0.1,
    return_info: bool = False,
) -> Tuple[torch.Tensor, Optional[Dict[str, Any]]]:
    """
    FLIP: Fast computation of the global Lipschitz constant.

    Parameters
    ----------
    weights : sequence of tensors [W_0, ..., W_l]
        Each W_i has shape (n_{i+1}, n_i).
    return_info : bool

    Returns
    -------
    L : scalar tensor
        Estimated global Lipschitz constant.
    info : optional dict
    """
    if len(weights) < 1:
        raise ValueError("weights must be a non-empty sequence of 2D tensors.")
    if any(W.ndim != 2 for W in weights):
        raise ValueError("Every weight must be a 2D tensor.")

    # Consistency checks
    for i in range(len(weights) - 1):
        if weights[i].shape[0] != weights[i + 1].shape[1]:
            raise ValueError(
                f"Incompatible shapes: W_{i}.shape={weights[i].shape}, "
                f"W_{i+1}.shape={weights[i+1].shape}."
            )

    with torch.no_grad():
        device, dtype = weights[0].device, weights[0].dtype

        # If any layer is exactly zero, the whole network Lipschitz constant is zero.
        if any(torch.max(torch.abs(W)) == 0.0 for W in weights):
            L = torch.zeros((), device=device, dtype=dtype)
            info = {"alphas": [], "C_list": []} if return_info else None
            return L, info

        # Number of relaxed subproblems = number of hidden activations = len(weights) - 1
        l = len(weights) - 1

        # Precompute Omega_i and s_i for i = 1, ..., l
        # Omega_i = W_l W_{l-1} ... W_i
        Omega: List[Optional[torch.Tensor]] = [None] * (l + 1)
        s: List[Optional[torch.Tensor]] = [None] * (l + 1)

        Omega[l] = weights[-1]
        s[l] = spectral_norm_sq(weights[-1])

        for i in range(l - 1, 0, -1):
            Omega[i] = Omega[i + 1] @ weights[i]
            s[i] = spectral_norm_sq(Omega[i])

        # C_0 = I_{n_0}
        n0 = weights[0].shape[1]
        C_prev = torch.eye(n0, device=device, dtype=dtype)

        alphas: List[torch.Tensor] = [None]
        C_list: List[torch.Tensor] = [C_prev]
        subproblem_info_list: List[Optional[Dict[str, Any]]] = [None]

        for i in range(1, l + 1):
            Wi_1 = weights[i - 1]
            B = Wi_1 @ C_prev @ Wi_1.T

            eta_i = gemma - gemma * (0.25 ** (l - i))

            alpha_i, C_i, info_i = solve_relaxed_subproblem(
                B=B,
                Omega=Omega[i],
                s=s[i],
                eta=eta_i,
                return_info=return_info,
            )

            alphas += [alpha_i]
            C_list += [C_i]
            subproblem_info_list += [info_i]
            C_prev = C_i

        G_final = weights[-1] @ C_prev @ weights[-1].T
        L_sq = first_eigenvalue(G_final).clamp_min(0)
        L = torch.sqrt(L_sq)

        info = None
        if return_info:
            info = {
                "alphas": alphas,
                "C_list": C_list,
                "Omega_list": Omega[1:],
                "s_list": s[1:],
                "subproblem_info_list": subproblem_info_list,
            }

        return L, info