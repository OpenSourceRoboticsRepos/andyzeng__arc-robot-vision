function varargout = imrotate(I, angle, varargin)
% Octave shim: MATLAB accepts imrotate(I, angle, 'crop') (bbox as 3rd argument,
% method defaults to 'nearest'); octave-image 2.6 treats the 3rd argument as
% the interpolation method. imrotate_pkg.m is a renamed copy of the package's
% imrotate.m written into the package directory at image build time (Dockerfile).
  if numel(varargin) >= 1 && any(strcmpi(varargin{1}, {'crop', 'loose'}))
    varargin = [{'nearest'}, varargin];
  end
  [varargout{1:max(nargout,1)}] = imrotate_pkg(I, angle, varargin{:});
end
