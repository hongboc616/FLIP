# Source: https://github.com/YuezhuXu/ECLipsE/blob/main/src/eclipse_nn/eclipsE_fast.py
# The runtime is similar to that of their MATLAB versions.
# There is a small bug in the original source code: 
# since Python uses zero-based indexing, line 20 should read "i >= 1" instead of "i > 1".
# We have corrected this here.

import torch

def ECLipsE_Fast(weights):
    '''
        This function ...
            Args: ...
            Outputs: ...
    '''
    # length
    l = len(weights)

    for i in range(0, l-1):
        alpha, beta = 0, 1
        p = alpha * beta
        m = (alpha + beta) / 2

        di = weights[i].shape[0]
        Wi = weights[i]

        Xi_prev = Xi if i >= 1 else torch.eye(weights[i].shape[1])
        Inv_Xi_prev = torch.linalg.inv(Xi_prev)

        mat = Wi @ Inv_Xi_prev @ Wi.T
        eigvals, eigvecs = torch.linalg.eig(mat)
        li = 1 / (2 * m**2 * torch.max(eigvals.real))
        Xi = li * torch.eye(di) - li**2 * m**2 * mat


    Wl = weights[l-1]
    eigvals, eigvecs = torch.linalg.eig(Wl.T @ Wl @ torch.linalg.inv(Xi))
    oneoverF = torch.max(eigvals.real)
    Lip_sq_est = oneoverF
    Lip_est = torch.sqrt(Lip_sq_est)
    
    return Lip_est