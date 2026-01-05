from scipy.stats import unitary_group
import numpy as np
import quimb as qu
import math
from .apply_operators import inital_mpo, apply_depol_channel, apply_damp_channel, apply_kraus_op_one_site, apply_kraus_op_two_site, apply_depol_channel_one_site, apply_damp_channel_one_site

def generate_random_noisy_circuit(N,p, depth = 2):
    def random_one_site_unitary():
        return unitary_group.rvs(2)

    def random_two_site_unitary():
        return unitary_group.rvs(4)
    

    mpo = inital_mpo(N)
    mpo = apply_depol_channel(mpo,p)
    counts = {'no-gate': 0, '1-qubit': 0, '2-qubit': 0}
    choices = ['no-gate', '1-qubit', '2-qubit']

    for _ in range(depth):
        i = 0
        while i < N:
            if i == N - 1:
                choice = np.random.choice(['no-gate', '1-qubit'])
            else:
                choice = np.random.choice(choices)
            
            if choice == '2-qubit' and i < N - 1:

                mpo = apply_kraus_op_two_site(mpo, [i,i+1], random_two_site_unitary())
                mpo = apply_depol_channel_one_site(mpo,p,i)
                mpo = apply_depol_channel_one_site(mpo,p,i+1)
                counts['2-qubit'] += 1
                i += 2
            elif choice == '1-qubit':
                mpo = apply_kraus_op_one_site(mpo, i, [random_one_site_unitary()])
                mpo = apply_depol_channel_one_site(mpo,p,i)
                counts['1-qubit'] += 1
                i += 1
            else:
                counts['no-gate'] += 1
                i += 1
    return mpo

def generate_random_noisy_damp_circuit(N,p, depth = 2):
    def random_one_site_unitary():
        return unitary_group.rvs(2)

    def random_two_site_unitary():
        return unitary_group.rvs(4)
    

    mpo = inital_mpo(N)
    mpo = apply_damp_channel(mpo,p)
    counts = {'no-gate': 0, '1-qubit': 0, '2-qubit': 0}
    choices = ['no-gate', '1-qubit', '2-qubit']

    for _ in range(depth):
        i = 0
        while i < N:
            if i == N - 1:
                choice = np.random.choice(['no-gate', '1-qubit'])
            else:
                choice = np.random.choice(choices)
            
            if choice == '2-qubit' and i < N - 1:

                mpo = apply_kraus_op_two_site(mpo, [i,i+1], random_two_site_unitary())
                mpo = apply_damp_channel_one_site(mpo,p,i)
                mpo = apply_damp_channel_one_site(mpo,p,i+1)
                counts['2-qubit'] += 1
                i += 2
            elif choice == '1-qubit':
                mpo = apply_kraus_op_one_site(mpo, i, [random_one_site_unitary()])
                mpo = apply_damp_channel_one_site(mpo,p,i)
                counts['1-qubit'] += 1
                i += 1
            else:
                counts['no-gate'] += 1
                i += 1
    return mpo



def generate_simple_random_noisy_circuit(N):
    mpo = inital_mpo(N)

    def random_one_site_unitary():
        return qu.rand_uni(2)
    
    for i in range(N):
        mpo = apply_kraus_op_one_site(mpo, i, [random_one_site_unitary()])
    return mpo


## Compendium of Circuit Generators
def generate_random_circuit(mode, N, p = 0.2, d = 5):
    if mode == 'simple':
        return generate_simple_random_noisy_circuit(N)
    if mode == 'depol':
        return generate_random_noisy_circuit(N, p, d)
    if mode == 'damp':
        return generate_random_noisy_damp_circuit(N, p, d)
    




def generate_example_shallow_circuit(N,p):
    X,Y,Z = qu.pauli('X'), qu.pauli('Y'), qu.pauli('Z') 
    H = 1/math.sqrt(2)*(X + Z)
    cnot = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)

    # Initialize |0...0><0...0|
    mpo_initial = inital_mpo(N)


    #Apply 1-local depolarization channel
    mpo_1 = apply_depol_channel(mpo_initial,p)
    #Apply gates
    for i in range(N):
        apply_kraus_op_one_site(mpo_1,i,[H])

    for i in range(N-1):
        mpo_1 = apply_kraus_op_two_site(mpo_1,[i,i+1], cnot )

    # Apply 1-local depolarization channel again
    mpo_4 = apply_depol_channel(mpo_1,p)

    return mpo_4