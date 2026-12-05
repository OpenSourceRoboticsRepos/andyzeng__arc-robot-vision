-- Replication helper: compare the GPU (cunn) and CPU (nn) forward of a converted
-- suction model on the bundled demo image. usage: th check_gpu_vs_cpu.lua model.t7
require 'inn'; require 'cutorch'; require 'cunn'; require 'image'; require 'nnx'
paths.dofile('/opt/arc-robot-vision/suction-based-grasping/convnet/SpatialSymmetricPadding.lua')
local mean = {0.485,0.456,0.406}; local std = {0.229,0.224,0.225}
local dir = '/opt/arc-robot-vision/suction-based-grasping/convnet/demo/'
local c = image.load(dir..'test-image.color.png'):float(); for k=1,3 do c[k]:add(-mean[k]):div(std[k]) end
local d = image.load(dir..'test-image.depth.png'):float(); d = (d*65536/10000):clamp(0,1.2)
local di = d:cat(d,1):cat(d,1); for k=1,3 do di[k]:add(-mean[k]):div(std[k]) end
local g = torch.load(arg[1]):cuda(); g:evaluate()
local og = nn.SpatialSoftMax():float():forward(g:forward({c:view(1,3,480,640):cuda(), di:view(1,3,480,640):cuda()}):float())
local cpu = g:clone():float(); cpu:evaluate()
local oc = nn.SpatialSoftMax():float():forward(cpu:forward({c:view(1,3,480,640), di:view(1,3,480,640)}))
local diff = (og-oc):abs():max()
print(string.format('[check] suction affordance GPU min %.4f max %.4f | CPU min %.4f max %.4f | max|GPU-CPU| = %.3g',
  og[1][2]:min(), og[1][2]:max(), oc[1][2]:min(), oc[1][2]:max(), diff))
if diff > 1e-3 then print('[check] MISMATCH'); os.exit(1) end
print('[check] OK')
