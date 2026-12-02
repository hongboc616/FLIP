# A pure Python implementation for LipSDP algorithm.
# Consistent with the results from the original MATLAB version of 
# LipSDP (https://github.com/arobey1/LipSDP), and a little faster.

import numpy as np
import cvxpy as cp

def compute_lipschitz_constant(weights, neuron_mode=False, solver=cp.MOSEK):
    """
    Compute the Lipschitz constant of an MLP with an arbitrary number of layers
    using semidefinite programming. The hidden layers use ReLU activations, and
    the output layer is linear.

    Parameters
    ----------
    weights : list of numpy.ndarray
        - A list of weight matrices of the form [W1, W2, ..., W_Lplus1].
        - W1.shape = (n1, n0), where n1 is the number of neurons in the first
          hidden layer and n0 is the input dimension.
        - W2.shape = (n2, n1), where n2 is the number of neurons in the second
          hidden layer.
        - ...
        - W_Lplus1.shape = (n_{L+1}, n_L), corresponding to the weight matrix
          of the output layer.

    neuron_mode : bool
        - True: introduce an independent nonnegative variable D_i for each neuron,
          forming a diagonal matrix T_i = diag(D_i).
        - False: introduce a single scalar D_i for the entire activation layer,
          forming T_i = D_i * I.

    solver : str
        - The CVXPY solver to use. The default is "cp.MOSEK".
        - If MOSEK is not installed, this can be changed to "cp.SCS",
          "cp.CVXOPT", or another solver that supports SDP.

    Returns
    -------
    L_value : float
        The computed global Lipschitz constant of the network (>= 0).
    """
    
    H = len(weights) - 1  # Number of hidden layers
    
    input_dim = weights[0].shape[1]
    
    # dims[i] denotes the number of neurons or channels in the i-th layer,
    # where i = 0 corresponds to the input layer.
    # We only need to track the dimensions up to the hidden layers;
    # the last layer (output layer) only appears when constructing W_{L+1}^T W_{L+1}.
    dims = [input_dim]  # Layer 0 (Input Layer)
    for i in range(H):
        dims.append(weights[i].shape[0])  # The dimension of the i-th hidden layer
    
    L_sq = cp.Variable(nonneg=True)  # L^2
    
    # Define T_i for each hidden layer i = 1, ..., H.
    #  - If neuron_mode=True, then T_i = diag(D_i), where D_i is a nonnegative
    #    vector with the same size as that layer.
    #  - If neuron_mode=False, then T_i = D_i * I.
    T_list = []
    for i in range(1, H+1):
        layer_dim = dims[i]  # Number of neurons in this hidden layer
        if neuron_mode:
            D_i = cp.Variable(layer_dim, nonneg=True)
            T_i = cp.diag(D_i)
        else:
            D_i = cp.Variable(nonneg=True)
            T_i = D_i * np.eye(layer_dim)
        T_list.append(T_i)
    
    # Construct a matrix M consisting of large blocks (a total of (H+1)×(H+1) blocks)
    M_blocks = []
    for i in range(H+1):  # i and j both range from 0 to H
        row_blocks = []
        for j in range(H+1):
            
            if i == 0 and j == 0:
                block = -L_sq * np.eye(dims[0])
            
            elif i == j and 1 <= i < H:
                block = -2 * T_list[i-1]
            
            elif i == j and i == H:
                block = -2 * T_list[H-1] + weights[H].T @ weights[H]
            
            elif j == i + 1 and i < H:
                block = weights[i].T @ T_list[i]
            
            elif j == i - 1 and i > 0:
                block = T_list[i-1] @ weights[i-1]
            
            else:
                block = np.zeros((dims[i], dims[j]))
            
            row_blocks.append(block)
        
        M_blocks.append(row_blocks)
    
    M = cp.bmat(M_blocks)
    
    # Constraint: M << 0 (negative semidefinite)
    constraints = [M << 0]
    problem = cp.Problem(cp.Minimize(L_sq), constraints)
    
    problem.solve(solver=solver, verbose=True)
    
    L_value = np.sqrt(L_sq.value)
    return L_value

def LipSDP(weights, segment_len=6, neuron_mode=False):
    """
    LipSDP for Deep Neural Networks, using standard partitioning approximation.
    Split weights into segments of length segment_len. For each segment, call
    compute_lipschitz_constant if its length is greater than 1; if its length is 1,
    directly take the spectral norm of the matrix. Finally, multiply all returned
    values together.
    """
    assert segment_len >= 1

    L = 1.0
    for i in range(0, len(weights), segment_len):
        seg = weights[i:i + segment_len]
        if len(seg) > 1:
            L *= float(compute_lipschitz_constant(seg, neuron_mode))
        else:
            L *= float(np.linalg.norm(seg[0], ord=2))
    return L