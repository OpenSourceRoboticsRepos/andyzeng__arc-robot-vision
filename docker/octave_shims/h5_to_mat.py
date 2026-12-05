# helper for hdf5read.m: dataset -> .mat with MATLAB (reversed) dimension order
import sys, h5py, numpy as np, scipy.io as sio
a = np.asarray(h5py.File(sys.argv[1], 'r')[sys.argv[2]][...])
a = np.transpose(a, list(range(a.ndim))[::-1]).astype(np.float64)
sio.savemat(sys.argv[3], {'data': a})
