function B = imgaussfilt(A, sigma)
% Octave shim for MATLAB imgaussfilt(A, sigma) (default filter size
% 2*ceil(2*sigma)+1, 'replicate' padding), not in Octave image 2.6.
  if nargin < 2, sigma = 0.5; end
  sz = 2*ceil(2*sigma)+1;
  B = imfilter(A, fspecial('gaussian', sz, sigma), 'replicate');
end
