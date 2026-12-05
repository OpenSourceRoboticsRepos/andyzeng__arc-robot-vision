-- Replication helper (not upstream): convert cudnn.* modules of a Torch7 model
-- to nn/cunn equivalents and save it (weights stay CudaTensor).
-- Why: with cuDNN 7.6.5 (CUDA 10.2) on an Ampere GPU (sm_86, PTX JIT) the
-- cudnn.SpatialConvolution forward of the ResNet stem silently returns
-- near-zero garbage (constant affordance maps), while THCUNN (cunn) kernels
-- are correct (checked against the CPU forward by check_gpu_vs_cpu.lua).
-- usage: th convert_cudnn_to_nn.lua in.t7 out.t7
require 'cutorch'; require 'cunn'; require 'cudnn'; require 'nnx'
pcall(require, 'inn')
local src = '/opt/arc-robot-vision/suction-based-grasping/convnet/SpatialSymmetricPadding.lua'
if paths.filep(src) then paths.dofile(src) end
pcall(require, 'DistanceRatioCriterion')
local inp, out = arg[1], arg[2]
local m = torch.load(inp)
-- walk containers by hand: the image-matching snapshots contain a raw Lua table
-- inside an nn.Sequential, which breaks Module:apply() / cudnn.convert(model)
local n0, n1 = 0, 0
local function conv(node)
  for i, c in ipairs(node.modules or {}) do
    if torch.isTypeOf(c, 'nn.Module') then
      if c.modules then conv(c)
      elseif torch.type(c):find('^cudnn') then
        n0 = n0 + 1; node.modules[i] = cudnn.convert(c, nn)
        if torch.type(node.modules[i]):find('^cudnn') then n1 = n1 + 1 end
      end
    end
  end
end
if m.modules then conv(m) else m = cudnn.convert(m, nn) end
torch.save(out, m)
print(string.format('[convert] %s: %d cudnn modules -> %d left; saved %s', inp, n0, n1, out))
