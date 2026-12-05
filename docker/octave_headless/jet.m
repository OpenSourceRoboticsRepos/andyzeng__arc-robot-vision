function map = jet(n)
% headless shim: Octave's jet() with no argument queries the current figure;
% MATLAB/Octave default length is 64. Same formula as Octave 4.2 jet.m.
  if nargin < 1, n = 64; end
  if n == 1, map = [0 1 1]; return; end
  nel = ceil(n/4); idx = linspace(0,1,n)';
  r = min(max(4*idx - 1.5, 0), 1); r = min(r, max(-4*idx + 4.5, 0));
  g = min(max(4*idx - 0.5, 0), 1); g = min(g, max(-4*idx + 3.5, 0));
  b = min(max(4*idx + 0.5, 0), 1); b = min(b, max(-4*idx + 2.5, 0));
  map = [r g b];
end
