from itertools import product
import quimb.tensor as qtn
import quimb as qu
from scipy.linalg import expm
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def generate_pauli_strings(k = 2):
    """
    Generate all possible Pauli strings of length k.
    """
    paulis = ['X', 'Y', 'Z', 'I']
    all_strings = [''.join(p) for p in product(paulis, repeat=k)]
    all_strings.remove('I' * k)  # Remove the identity string
    return all_strings


def generate_pauli_matrices(k=1):
    """
    Generate all possible Pauli matrices of length k as a dictionary.
    """
    paulis = ['X', 'Y', 'Z']
    m = len(paulis)
    single_paulis = {paulis[i]: qu.pauli(paulis[i]) for i in range(m)}
    previous_iter = single_paulis
    
    for _ in range(2, k+1):
        new_iter = {}
        for single_pauli_label, single_pauli in single_paulis.items():
            for label, observable in previous_iter.items():
                new_label = label + single_pauli_label
                new_observable = qu.kron(observable, single_pauli)
                new_iter[new_label] = new_observable
        previous_iter = new_iter
    
    return previous_iter

def mpo_from_pauli_string(pauli_string: str):
    """
    Build an MPO from a Pauli string label.
    """
    ops = [qu.pauli(letter) for letter in pauli_string]
    if len(ops) == 1:
        O_mpo = qtn.MatrixProductOperator.from_dense(
            ops[0],
            upper_ind_id='k{}',
            lower_ind_id='b{}'
        )
        return O_mpo
    # else build multi-site MPO
    tensors = [op.reshape(1, 1, 2, 2) for op in ops]
    O_mpo = qtn.MatrixProductOperator(
        tensors,
        upper_ind_id='k{}',
        lower_ind_id='b{}',

    )
    return O_mpo




def generate_identity_mpo(size: int):
    """
    Generate an identity MPO of given size.
    """
    return mpo_from_pauli_string('I'*size)


def generate_pauli_mpos(k=1):
    """
    Generate all possible Pauli MPOs of length k as a dictionary.
    """
    strings = generate_pauli_strings(k)
    mpos = {s:mpo_from_pauli_string(s) for s in strings}
    return mpos

def embed_pauli_mpo(label, index, total_size):
    """
    Embed a Pauli MPO at a given block index in a system of total_size.
    """
    full_label = embed_pauli_string(label,index,total_size)
    return mpo_from_pauli_string(full_label)


def embed_pauli_string(pauli_string: str, block_index: int, N: int): 
    """
    Embed a Pauli string at a given block index in a system of size N.
    """
    block_size = len(pauli_string)
    start_index = block_index
    finish_index= start_index+block_size
    first_block = "I"*start_index
    second_block= "I"*(N-finish_index)
    full_label = first_block+pauli_string+second_block
    return full_label


def pauli_string_to_sparse(pauli_str):
    """
    Convert a Pauli string to a sparse matrix.
    """
    sparse = None
    for p in pauli_str:
        if p == 'I':
            m = sp.identity(2, format='csr', dtype=complex)
        elif p == 'X':
            m = sp.csr_matrix(qu.pauli('X'))
        elif p == 'Y':
            m = sp.csr_matrix(qu.pauli('Y'))
        elif p == 'Z':
            m = sp.csr_matrix(qu.pauli('Z'))
        else:
            raise ValueError(f"Unknown pauli: {p}")
        sparse = m if sparse is None else sp.kron(sparse, m, format='csr')
    return sparse