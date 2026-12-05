function data = hdf5read(fname, dset)
% Octave shim for MATLAB hdf5read (replication helper, not upstream).
% Reads dataset `dset` with python3/h5py (h5_to_mat.py) and returns it with
% MATLAB's reversed dimension order, as MATLAB's hdf5read does.
  tmp = [tempname() '.mat'];
  helper = fullfile(fileparts(mfilename('fullpath')), 'h5_to_mat.py');
  [st, out] = system(sprintf('python3 "%s" "%s" "%s" "%s"', helper, fname, dset, tmp));
  if st ~= 0, error('hdf5read shim failed: %s', out); end
  S = load(tmp); delete(tmp); data = S.data;
end
