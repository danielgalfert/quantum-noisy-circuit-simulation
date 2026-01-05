import numpy as np
from scipy.optimize import minimize
import quimb as qu
import quimb.tensor as qtn
import matplotlib.pyplot as plt
import os
from typing import List
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .apply_operators import reorder_indexes_mpo
from .generate_random_circuits import generate_random_circuit
from .save_results import save_convergence_results, load_convergence_results
from .pauli_strings import generate_pauli_mpos




def maximum_entropy_recovery_sparse(shallow_circ: qtn.MatrixProductOperator, K: int, beta = 1.0 ,pauli_strings = 0):
    N = shallow_circ.L

    if pauli_strings == 0:
        pauli_strings = generate_pauli_mpos(K)
    
    ## Calculate marginals
    marginals = []
    for i in range(N-K+1):
        keep = [i + j for j in range(K)]
        m = qu.partial_trace(shallow_circ.to_dense(), [2]*N, keep=keep)
        m = qu.partial_trace(shallow_circ.to_dense(), [2]*N, keep=keep)
        marginal_mpo = qtn.MatrixProductOperator.from_dense(m)
        reorder_indexes_mpo(marginal_mpo)
        marginals.append(marginal_mpo)

    ## Calculate expectations for each marginal and embed them into the full system
    expectation_dictionary = {}
    mpo_dictionary = {}
    sparse_observable_dictionary = {}

    for index, marginal in enumerate(marginals):
        for label, mpo in pauli_strings.items():
            expectation = np.real_if_close(marginal @ mpo, tol = 1e-10)

            ##Fill in with appropriate identities 
            start_index = index
            finish_index= start_index+K

            first_block = "I"*start_index
            second_block= "I"*(N-finish_index)

            full_label = first_block+label+second_block

            ##Generate the full MPO from the label
            ops = [qu.pauli(letter) for letter in full_label]
            if len(ops) == 1:
                pauli_mpo = qtn.MatrixProductOperator.from_dense(
                    ops[0],
                    upper_ind_id='k{}',
                    lower_ind_id='b{}'
                )
            else:
                tensors = [op.reshape(1, 1, 2, 2) for op in ops]
                pauli_mpo = qtn.MatrixProductOperator(
                    tensors,
                    upper_ind_id='k{}',
                    lower_ind_id='b{}',
                )
            reorder_indexes_mpo(pauli_mpo)

            ## Add it to the dictionaries of expectations, mpos and its sparse representation
            if full_label in expectation_dictionary:
                expectation_dictionary[full_label].append(expectation) ## RECHECK
            else:
                expectation_dictionary[full_label] = [expectation]
            mpo_dictionary[full_label] = pauli_mpo

            sparse = None
            for p in full_label:
                sparse = qu.pauli(p) if sparse is None else sp.kron(sparse, qu.pauli(p), format='csr')
            sparse_observable_dictionary[full_label] = sparse

    for key in expectation_dictionary.keys():
        if len(expectation_dictionary[key]) == 1:
            expectation_dictionary[key] = expectation_dictionary[key][0]
        else:
            expectation_dictionary[key] = np.mean(expectation_dictionary[key])


    for key in expectation_dictionary.keys():
        if key.count('Y') % 2 == 1:
            expectation_dictionary[key] = -expectation_dictionary[key] # Y expectations are negative in the MER
    def build_exponential(l: List[float]):
        dim = 2**N
        H_sparse = sp.csr_matrix((dim, dim))
        for i, observable_sparse in enumerate(sparse_observable_dictionary.values()):
            H_sparse += l[i] * observable_sparse

        H_sparse = 0.5 * (H_sparse + H_sparse.conj().T)
        expH = spla.expm((-beta  * H_sparse).tocsc())
        Z_value = expH.diagonal().sum()

        if Z_value < 1e-10:
            Z_value = 1e-10

        for i in range(expH.shape[0]):
            expH[i,i] = expH[i,i].real 

        sigma = expH / Z_value ## -> e^(-beta * H_sparse) / Z

        sigma_real = 0.5 * (sigma + sigma.conj().T)


        return sigma_real, Z_value

    def objective_function_and_gradient(l: List[float]):
        sigma, Z_value = build_exponential(l)

        expectations_estimated = []
        for O in sparse_observable_dictionary.values():
            # Use full trace for complex matrices
            tr = np.trace(sigma.toarray() @ O)
            expectations_estimated.append(tr.real if np.isclose(tr.imag, 0) else tr)
        
        expectations_observed = [expectation_dictionary[key] for key in sparse_observable_dictionary.keys()]
        
        # Complex-safe objective
        f_val = np.log(Z_value) + beta * np.dot(l, expectations_observed)
        grad = beta * (np.array(expectations_observed) - np.array(expectations_estimated))
        
        return np.real(f_val), np.real(grad)
    
    init_guess = np.zeros(len(expectation_dictionary), dtype=np.complex128)

    res = minimize(
        fun=objective_function_and_gradient,
        x0=init_guess,
        jac=True,
        method='L-BFGS-B',
        options={
            'disp': False,
            'maxiter': 1000,
            'ftol': 1e-10,
            'gtol': 1e-10
        }
    )
        
    m, z = build_exponential(res.x)
    return m.toarray()

def compare_convergence_speed(mode, N, K, d=2, beta=1.0, b=5):
    probability_choices = [0.1 * i for i in range(10)]

    # results_mean[k] and results_std[k] are lists over p
    results_mean = {}
    results_std = {}

    ## results[k][prob] = trace distance between original circuit and MER estimate
    for k in range(1, K + 1):
        pauli_strings = generate_pauli_mpos(k)
        mean_list = []
        std_list = []

        for prob_choice in probability_choices:
            print(f"d: {d} | N: {N} | k: {k} | beta: {beta} | p: {prob_choice}")

            dists = []
            for run in range(b):
                print(f"    run {run+1}/{b}")
                random_circ = generate_random_circuit(mode, N, prob_choice, d)
                state = maximum_entropy_recovery_sparse(
                    random_circ, k, beta=beta, pauli_strings=pauli_strings
                )
                tr_dist = qu.trace_distance(random_circ.to_dense(), state)
                dists.append(tr_dist)

            mean_list.append(np.mean(dists))
            std_list.append(np.std(dists, ddof=1))  # sample std

        results_mean[k] = mean_list
        results_std[k] = std_list

    return probability_choices, results_mean, results_std


def plot_grouped_trace_distances(mode, betas, parameters, d=2, num_repeats=5):
    num_rows = len(parameters)
    num_cols = len(betas)
    fig1, axs1 = plt.subplots(num_rows, num_cols, figsize=(5*num_cols, 6*num_rows), squeeze=False)
    fig2, axs2 = plt.subplots(num_rows, num_cols, figsize=(5*num_cols, 6*num_rows), squeeze=False)

    for row, par in enumerate(parameters):
        N, K = par
        for col, beta in enumerate(betas):
            probability_choices, results_mean, results_std = compare_convergence_speed(
                mode, N, K, d, beta=beta, b=num_repeats
            )


            save_convergence_results(results_mean, N, K, beta)

            # Linear y axis
            for k in results_mean:
                mean_vals = np.array(results_mean[k])
                std_vals = np.array(results_std[k])

                axs1[row, col].plot(
                    probability_choices,
                    mean_vals,
                    marker='o',
                    label=f"k={k}"
                )
                # variance band: mean ± std
                axs1[row, col].fill_between(
                    probability_choices,
                    mean_vals - std_vals,
                    mean_vals + std_vals,
                    alpha=0.2
                )

            axs1[row, col].set_title(f"N={N}, K={K}, beta={beta}")
            axs1[row, col].set_xlabel("probability p")
            axs1[row, col].set_ylabel("Trace distance (linear)")
            axs1[row, col].legend()
            axs1[row, col].grid(True)

            # Log y axis
            for k in results_mean:
                mean_vals = np.array(results_mean[k])
                std_vals = np.array(results_std[k])

                # Avoid problems by clipping
                lower = np.clip(mean_vals - std_vals, 1e-12, None)
                upper = np.clip(mean_vals + std_vals, 1e-12, None)

                axs2[row, col].plot(
                    probability_choices,
                    mean_vals,
                    marker='o',
                    label=f"k={k}"
                )
                axs2[row, col].fill_between(
                    probability_choices,
                    lower,
                    upper,
                    alpha=0.2
                )

            axs2[row, col].set_title(f"N={N}, K={K}, beta={beta}")
            axs2[row, col].set_xlabel("probability p")
            axs2[row, col].set_ylabel("Trace distance (log)")
            axs2[row, col].set_yscale("log")
            axs2[row, col].legend()
            axs2[row, col].grid(True)

    plt.tight_layout()
    save_dir = "graphs/grouped_parameters"
    os.makedirs(save_dir, exist_ok=True)

    filename1 = os.path.join(save_dir, f"d_{d}_mode_{mode}_linear.png")
    filename2 = os.path.join(save_dir, f"d_{d}_mode_{mode}_log.png")
    fig1.savefig(filename1, dpi=300, bbox_inches="tight")
    fig2.savefig(filename2, dpi=300, bbox_inches="tight")
    plt.show()

