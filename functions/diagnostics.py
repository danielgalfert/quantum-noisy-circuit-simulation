
import numpy as np
import quimb as qu


def run_diag(A,B):
    real_diff = np.max(np.abs(A.real - B.real))
    imag_diff = np.max(np.abs(A.imag - B.imag))
    print("Max real part difference:", real_diff)
    print("Max imaginary part difference:", imag_diff)
    print("Trace distance:", qu.trace_distance(A, B))
    imag_ratio = np.linalg.norm(B.imag) / np.linalg.norm(B)
    print("Relative imaginary weight:", imag_ratio)

    # --- Diagnostics: Print expectation values for X, Y, Z on each site ---
    def print_site_expectations(rho, label):
        N = int(np.log2(rho.shape[0]))
        paulis = {'X': np.array([[0,1],[1,0]]), 'Y': np.array([[0,-1j],[1j,0]]), 'Z': np.array([[1,0],[0,-1]])}
        print(f"\n{label} site expectations:")
        for i in range(N):
            # Partial trace to get single-site reduced density matrix
            keep = [i]
            reduced = qu.partial_trace(rho, [2]*N, keep=keep)
            for p, op in paulis.items():
                exp_val = np.trace(reduced @ op)
                print(f"Site {i} <{p}>: {exp_val}")

    print_site_expectations(A, "Original")
    print_site_expectations(B, "Recovered")

    # --- Diagnostics: Print eigenvalues of recovered state ---
    eigvals = np.linalg.eigvalsh(B)
    print("Eigenvalues of recovered state:", eigvals)
    print("Min eigenvalue:", np.min(eigvals))
    print("Max eigenvalue:", np.max(eigvals))

    # Check Hermiticity of original and recovered states
    print("Original Hermitian:", np.allclose(A, A.conj().T))
    print("Recovered Hermitian:", np.allclose(B, B.conj().T))

def check_hermiticity(matrix, tol=1e-10):
    """
    Print the maximum norm of the anti-Hermitian part of a matrix.
    """
    antiherm = matrix - matrix.conj().T
    max_norm = np.max(np.abs(antiherm))
    print(f"Max anti-Hermitian part: {max_norm}")
    if max_norm > tol:
        print("WARNING: Matrix is not Hermitian!")
    else:
        print("Matrix is Hermitian (within tolerance).")