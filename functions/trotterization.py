import numpy as np
import quimb as qu
import quimb.tensor as qtn
from scipy.linalg import expm
import matplotlib.pyplot as plt

from .apply_operators import reorder_indexes_mpo

### TROTTERIZATION

def build_exact_mpo_exponential(local_ham: qtn.LocalHam1D, x=1.0, compress_cutoff=None):
    
    L = local_ham.nsites
    d = 2  # assumes qubits
    H_dense = np.zeros((d**L, d**L), dtype=complex)

    # Build dense Hamiltonian
    for where, H_term in local_ham.terms.items():
        H_dense += qu.ikron(H_term, dims=[d]*L, inds=where)

    # Compute exp(x * H)
    U_dense = expm(x * H_dense)

    # Convert to MPO
    U_mpo = qtn.MatrixProductOperator.from_dense(U_dense)
    reorder_indexes_mpo(U_mpo)
    # Optional compression
    if compress_cutoff is not None:
        U_mpo.compress(cutoff=compress_cutoff)

    return U_mpo

def trotterization(H: qtn.LocalHam1D, trotter_step: int, cutoff_threshold: float):
    step = H.build_mpo_propagator_trotterized(x=1 / trotter_step)
    final_mpo = step

    for _ in range(trotter_step - 1):
        final_mpo = final_mpo.apply(step)
        final_mpo.compress(cutoff=cutoff_threshold)

    return final_mpo



def test_trottertization(lh : qtn.LocalHam1D ,cutoff):

    UE = build_exact_mpo_exponential(lh,compress_cutoff=None).to_dense()
    vec = np.linspace(1, 100, 20, dtype=int)
    results = []
    rel_results = []
    for r in vec:
        U_T = trotterization(lh,trotter_step=r, cutoff_threshold= cutoff)
        UT = U_T.to_dense()
    
        results.append(qu.trace_distance(UT,UE))
        rel_results.append(qu.trace_distance(UT,UE))

    plt.figure(figsize=(10, 6))
    plt.plot(vec, results, marker='o', linestyle='-', linewidth=2)
    plt.title('Progression of Numerical Values')
    plt.xlabel('Step')
    plt.ylabel('Value')
    plt.grid(True)
    plt.tight_layout()

    # Display the plot
    plt.show()
    
    for i in range(len(results)):
        print(f'Iteration {i+1} with trotter step {vec[i]} yields absolute error {results[i]} and relative error {rel_results[i]}')

    return UT


## Create example 1DLocalHam

def create_example_1DLocalHam(N: int):
    custom_terms = {}
    for i in range(N - 1):
        w = 1 + 0.1 * i
        H_ = w * (qu.kron(qu.pauli('X'), qu.pauli('X')) +
                qu.kron(qu.pauli('Y'), qu.pauli('Y')) +
                qu.kron(qu.pauli('Z'), qu.pauli('Z')))
        custom_terms[(i, i + 1)] = H_
    return qtn.LocalHam1D(L=N, H2=custom_terms)