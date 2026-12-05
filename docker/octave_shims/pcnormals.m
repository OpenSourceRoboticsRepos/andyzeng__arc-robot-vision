function normals = pcnormals(pc, k)
% Octave shim for MATLAB pcnormals(ptCloud, K) (Computer Vision Toolbox):
% PCA normal (smallest-eigenvalue eigenvector) of the K nearest neighbours of
% every point, computed by pcnormals_knn.py (scipy cKDTree). Orientation is
% arbitrary as in MATLAB; the callers flip normals towards the sensor.
  if nargin < 2, k = 6; end
  pts = pc.Location;
  if size(pts, 1) < 3, normals = zeros(size(pts, 1), 3); return; end  % empty foreground
  tin = [tempname() '.mat']; tout = [tempname() '.mat'];
  save('-v6', tin, 'pts');
  helper = fullfile(fileparts(mfilename('fullpath')), 'pcnormals_knn.py');
  [st, out] = system(sprintf('python3 "%s" "%s" "%s" %d', helper, tin, tout, k));
  if st ~= 0, error('pcnormals shim failed: %s', out); end
  S = load(tout); normals = S.n; delete(tin); delete(tout);
end
