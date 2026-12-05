function pc = pointCloud(xyz)
% Octave shim for MATLAB pointCloud (Computer Vision Toolbox): only .Location.
  pc = struct('Location', double(xyz));
end
