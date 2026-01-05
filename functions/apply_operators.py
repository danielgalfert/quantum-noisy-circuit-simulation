import quimb.tensor as qtn
import quimb as qu
import numpy as np
import math


def inital_mpo(N):
    psi_initial = qtn.MPS_computational_state('0' * N)
    #Turn into MPO
    bra = psi_initial.H.reindex({f'k{i}': f'b{i}' for i in range(psi_initial.L)}) 
    rho_tn = bra & psi_initial
    for i in range(rho_tn.L):                           
        rho_tn = rho_tn.contract(f'I{i}')
    rho_tn.fuse_multibonds_()


    mpo_initial = rho_tn.view_as_(                     
        qtn.MatrixProductOperator,
        L=psi_initial.L, cyclic=False,
        upper_ind_id='k{}',                
        lower_ind_id='b{}'
    )
    return mpo_initial


def reorder_indexes(T):
    inds = list(T.inds)  
    k_leg = next(i for i in inds if str(i).startswith('k'))
    b_leg = next(i for i in inds if str(i).startswith('b'))

    bond_legs = [i for i in inds if i not in (k_leg, b_leg)]

    new_order = bond_legs + [b_leg, k_leg]
    
    T.transpose(*new_order,inplace= True)


def reorder_indexes_mpo(mpo):
    for T in mpo.tensors:
        reorder_indexes(T)


def apply_depol_channel(mpo, p):

    I = qu.eye(2)
    X,Y,Z = qu.pauli('X'), qu.pauli('Y'), qu.pauli('Z')
    K = [ np.sqrt(1 - 3*p/4) * I ] + [ np.sqrt(p/4) * P for P in (X,Y,Z) ]

    #Reorder indexes so that physical bonds are always last
    reorder_indexes_mpo(mpo)

    for T in mpo:
        bond_shape = T.data.shape[:-2]     
        d_phys     = T.data.shape[-1] 

        flat = T.data.reshape(-1, d_phys, d_phys).astype(np.complex128)

        out_flat = np.stack([qu.kraus_op(rho_loc, K) for rho_loc in flat])  
        newdat = out_flat.reshape(*bond_shape, d_phys, d_phys)
        T.modify(data=newdat)
    return mpo


def apply_damp_channel(mpo, p):

    K_0 = [[1,0],[0,math.sqrt(1-p)]]
    K_1 = [[0,math.sqrt(p)],[0,0]]
    K = [ K_0, K_1 ]

    #Reorder indexes so that physical bonds are always last
    reorder_indexes_mpo(mpo)

    for T in mpo:
        bond_shape = T.data.shape[:-2]     
        d_phys     = T.data.shape[-1] 

        flat = T.data.reshape(-1, d_phys, d_phys).astype(np.complex128)

        out_flat = np.stack([qu.kraus_op(rho_loc, K) for rho_loc in flat])  
        newdat = out_flat.reshape(*bond_shape, d_phys, d_phys)
        T.modify(data=newdat)
    return mpo

def circ_to_mpo(circ):
    tn_uni = circ.get_uni()
    for site in tn_uni.site_tags:
        tn_uni ^= site
    tn_uni.fuse_multibonds_()
    mpo = tn_uni.view_as_(
        qtn.MatrixProductOperator,
        cyclic=False,
        L=circ.N,
    )
    return mpo

def apply_kraus_op_one_site(mpo,site,Ek):
    if site > mpo.L:
        print("Site outside of bounds")
        return 0
    
    T = mpo[site]
    bond_shape = T.data.shape[:-2]     
    d_phys     = T.data.shape[-1] 

    flat = T.data.reshape(-1, d_phys, d_phys)
    out_flat = np.stack([qu.kraus_op(rho_loc, Ek) for rho_loc in flat])
    newdat = out_flat.reshape(*bond_shape, d_phys, d_phys)
    mpo[site].modify(data = newdat)

    return mpo

def apply_kraus_op_two_site(mpo, sites, operator):
    f = mpo.tensors[sites[0]]
    s = mpo.tensors[sites[1]]

    b0 = f'b{sites[0]}'
    b1 = f'b{sites[1]}'
    k0 = f'k{sites[0]}'
    k1 = f'k{sites[1]}'

    
    T = f.contract(s)
    reorder_indexes(T)
    fuse_map = {'b':[b0,b1], 'k':[k0,k1]}
    
    T.fuse(fuse_map, inplace = True)
    reorder_indexes(T)
    dm_total = T.data.astype(np.complex128)
    
    
    
    for idx in np.ndindex(*dm_total.shape[:-2]):
        # idx is () in the 2-D case, (i,) in the 3-D case, or (i,j) in the 4-D case
        dm = dm_total[idx]                          # this is a (z,z) array
        dm_total[idx] = qu.kraus_op(dm, [operator])

    T.modify(data = dm_total)
    unfuse_map = {'b':[b0,b1], 'k':[k0,k1]}
    new_shape_map = {'b':[2,2], 'k':[2,2]}
    T.unfuse(unfuse_map, new_shape_map, inplace=True)

    final_tensor = qtn.tensor_split(T, left_inds=[b0,k0])
    reorder_indexes_mpo(final_tensor)

    tensor_0 = final_tensor.tensors[0]
    tensor_1 = final_tensor.tensors[1]

    mpo.tensors[sites[0]].modify(data = tensor_0.data, inds = tensor_0.inds, tags = [f'I{sites[0]}'] )
    mpo.tensors[sites[1]].modify(data = tensor_1.data, inds = tensor_1.inds, tags = [f'I{sites[1]}'] )

    return mpo


def apply_kraus_op_n_sites(mpo, operator, sites):
    
    tensors = [mpo.tensors[s] for s in sites]
    bras = [f'b{s}' for s in sites] 
    kets = [f'k{s}' for s in sites] 

    contracted_tensor = tensors[0]
    for i in range(1, len(tensors)):
        contracted_tensor = contracted_tensor.contract(tensors[i]) 

    reorder_indexes(contracted_tensor)

    index_map = {'b':bras, 'k':kets}
    contracted_tensor.fuse(index_map, inplace = True) 
    reorder_indexes(contracted_tensor)

    dm_total = contracted_tensor.data.astype(np.complex128)

    for idx in np.ndindex(*dm_total.shape[:-2]):
        # idx is () in the 2-D case, (i,) in the 3-D case, or (i,j) in the 4-D case
        dm = dm_total[idx]                          # this is a (z,z) array
        dm_total[idx] = qu.kraus_op(dm, [operator])

    contracted_tensor.modify(data = dm_total)

    new_shape = [2 for i in range(len(sites))]
    new_shape_map = {'b':new_shape, 'k':new_shape}
    contracted_tensor.unfuse(index_map, new_shape_map, inplace=True)

    
    final_tensors = [0]* len(sites)
    leftover_tensor_net = contracted_tensor
    for i in range(len(sites)):
        tensor_net = qtn.tensor_split(leftover_tensor_net, left_inds=[bras[i],kets[i]])
        final_tensors[i] = tensor_net.tensors[0]
        leftover_tensor_net = tensor_net.tensors[1]  
        
    

    for i in range(len(sites)):
        mpo.tensors[sites[i]].modify(data = final_tensors[i].data, inds = final_tensors[i].inds, tags = [f'I{sites[i]}'] )

    reorder_indexes_mpo(mpo)

    return mpo



def apply_depol_channel_one_site(mpo, p, site):
    I = qu.eye(2)
    X,Y,Z = qu.pauli('X'), qu.pauli('Y'), qu.pauli('Z')
    K = [ np.sqrt(1 - 3*p/4) * I ] + [ np.sqrt(p/4) * P for P in (X,Y,Z) ]
    return apply_kraus_op_one_site(mpo, site, K)


def apply_damp_channel_one_site(mpo, p, i):
    K_0 = [[1,0],[0,math.sqrt(1-p)]]
    K_1 = [[0,math.sqrt(p)],[0,0]]
    K = [ K_0, K_1 ]

    return apply_kraus_op_one_site(mpo, i, K)

