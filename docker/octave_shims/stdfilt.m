function J = stdfilt(I, nhood)
% Octave shim for MATLAB stdfilt (octave-image 2.6 fails on 3-D input with a
% 2-D neighbourhood: "even(3): out of bound 2"). Same definition as MATLAB:
% sample std (N-1) over nhood, symmetric padding, 2-D nhood applied per channel.
  if nargin < 2, nhood = ones(3); end
  I = double(I); nhood = double(nhood ~= 0); n = sum(nhood(:));
  [h, w] = size(nhood); ph = floor(h/2); pw = floor(w/2);
  J = zeros(size(I));
  for c = 1:size(I, 3)
    P = padarray(I(:,:,c), [ph pw], 'symmetric');
    s1 = conv2(P, rot90(nhood, 2), 'valid'); s2 = conv2(P.^2, rot90(nhood, 2), 'valid');
    J(:,:,c) = sqrt(max((s2 - s1.^2/n) / (n - 1), 0));
  end
end
