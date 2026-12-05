# helper for pcnormals.m: PCA normals of K nearest neighbours (scipy cKDTree)
import sys, numpy as np, scipy.io as sio
from scipy.spatial import cKDTree
p = sio.loadmat(sys.argv[1])['pts'].astype(np.float64)
k = min(int(sys.argv[3]), len(p))
_, idx = cKDTree(p).query(p, k=k)
out = np.empty_like(p)
for s in range(0, len(p), 20000):
    nb = p[idx[s:s + 20000]]
    nb = nb - nb.mean(1, keepdims=True)
    C = np.einsum('nki,nkj->nij', nb, nb)
    w, v = np.linalg.eigh(C)
    out[s:s + 20000] = v[:, :, 0]
sio.savemat(sys.argv[2], {'n': out})
