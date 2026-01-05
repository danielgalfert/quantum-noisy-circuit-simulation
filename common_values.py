
import quimb as qu
import quimb.tensor as qtn
import math 
import numpy as np

from .functions.apply_operators import inital_mpo


N = 3
p = 0.1
K = 1
mpo_initial = inital_mpo(N)

I = qu.eye(2)
X,Y,Z = qu.pauli('X'), qu.pauli('Y'), qu.pauli('Z') 
E = [ np.sqrt(1 - 3*p/4) * I ] + [ np.sqrt(p/4) * P for P in (X,Y,Z) ] 
cnot = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)

H = 1/math.sqrt(2)*(X + Z)
