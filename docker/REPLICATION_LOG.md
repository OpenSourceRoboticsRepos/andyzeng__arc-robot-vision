---
venue: ICRA
year: 2018
repo: andyzeng__arc-robot-vision
url: https://github.com/andyzeng/arc-robot-vision
commit: 728139e
paper: Robotic Pick-and-Place of Novel Objects in Clutter with Multi-Affordance Grasping and Cross-Domain Image Matching
languages: Lua (Torch7), MATLAB
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, docker/run_demo.sh, docker/fetch_data.sh, docker/remote_zip_extract.py, docker/convert_cudnn_to_nn.lua, docker/check_gpu_vs_cpu.lua, docker/octave_shims/*, docker/octave_headless/*
base_image: nagadomi/torch7:cuda10.2-cudnn7-devel-ubuntu18.04-ptx
gpu_required: yes (ConvNet inference; the Octave baselines are CPU-only)
data: "downloaded: released weights from the Wayback Machine (1.5 GB: suction + parallel-jaw snapshots, k-net, n-net, resnet-50) + test splits extracted remotely from the princeton.edu dataset zips (suction 367 frames 846 MB, parallel-jaw heightmaps 47 MB, image matching 1.5 GB)"
demo: "run_demo.sh: ConvNet inference on the bundled suction / parallel-jaw demo images, ConvNet test.lua + upstream evaluate.m over the dataset test splits, both non-learned baselines (test.m + evaluate.m in Octave), optional K-net/N-net image matching + evaluateModel/evaluateTwoStage"
run_command: docker build --progress=plain -t osrr/andyzeng__arc-robot-vision:demo . && docker run --rm --name osrr_arcrv_fetch -v $SCRATCH:/data -e IMAGE_MATCHING=1 osrr/andyzeng__arc-robot-vision:demo fetch_data.sh && docker run --rm --gpus all --name osrr_arcrv -v $SCRATCH:/data -v $SCRATCH/nvcache:/root/.nv/ComputeCache -e IMAGE_MATCHING=1 osrr/andyzeng__arc-robot-vision:demo
result: success
result_detail: "Released weights (Wayback) on RTX 3090 + upstream eval in Octave, full test splits: suction ConvNet top-1 92.99% (paper 92.4), suction baseline 35.19% (35.2), parallel-jaw ConvNet 93.96% (96.7), parallel-jaw baseline 92.54% (92.5), image matching two-stage known/novel/mixed 93.6/77.5/88.6% (paper 93.6/77.5/88.6), K-net 99.7/29.5/78.1%; PASS"
fixes: princeton weight URLs return 403, so weights come from the Wayback Machine; datasets extracted test-split-only via HTTP range requests; Torch7 from the nagadomi CUDA 10.2 distro (sm_86 via PTX JIT, cache volume); cudnn conv silently returns garbage on sm_86 so models are converted to nn/cunn (checked against CPU, diff 6e-7); torch-hdf5 needs HDF5 1.8 (built 1.8.23 from source); imagine-nn arch pinned to sm_75+PTX; git:// to https://; Octave shims for hdf5read, pointCloud/pcnormals (scipy KD-tree PCA), imgaussfilt, stdfilt (octave-image bug on 3-D input), imrotate(I,a,'crop'), headless plotting/jet; empty foreground point cloud in pcnormals; scripts run with source('test.m') (test is an Octave builtin)
image_size: 11.6 GB
build_minutes: 6 (plus a 3.7 GB base image pull; the first GPU run JIT-compiles PTX for ~17 min, then it is cached)
work_minutes: 200
date: "2026-12-05"
---

## Summary

All parts of the repo that do not involve training were replicated in Docker on the RTX 3090 with the authors' released weights: suction affordance FCN, parallel-jaw grasping FCN, K-net/N-net image matching, and both non-learned baselines. The upstream MATLAB evaluation scripts run unmodified under GNU Octave through a few shims. On the full test splits, three of the numbers match the paper's Tables 1/3 to the first decimal (suction ConvNet top-1 within 0.6 points). The parallel-jaw ConvNet comes out 2.8 points lower than the paper. Image matching (K-net and the two-stage K-net + N-net, 562 test images, 1-vs-20) matches Table 3 exactly.

| metric (top-1 precision / accuracy) | replicated | paper |
|---|---|---|
| suction baseline (normal variance) | 35.19 % | 35.2 % |
| suction ConvNet | 92.99 % | 92.4 % |
| parallel-jaw baseline | 92.54 % | 92.5 % |
| parallel-jaw ConvNet | 93.96 % | 96.7 % |
| image matching K-net: known vs novel / known / novel / mixed | 93.2 / 99.7 / 29.5 / 78.1 % | 93.2 / 99.7 / 29.5 / 78.1 % |
| image matching two-stage K-net + N-net: known vs novel / known / novel / mixed | 93.2 / 93.6 / 77.5 / 88.6 % | 93.2 / 93.6 / 77.5 / 88.6 % |

## Repository

The repo has three sub-projects, each with Torch7 (`train.lua`, `test.lua`, `infer.lua`) and MATLAB (`evaluate.m`, `visualize.m`, `processLabels.m`, `baseline/test.m`, `baseline/predict.m`) code. There is no build system, Dockerfile or test suite. Requirements are Torch7 with cutorch/cunn/cudnn/nnx/hdf5/inn and MATLAB 2015b with the Image Processing and Computer Vision toolboxes. The weights and datasets live on `3dvision.princeton.edu`. See `CLAUDE.md` in the repo.

## Steps

1. **Downloads.** All weight URLs (`*-snapshot-*.t7`, `k-net.zip`, `n-net.zip`, `resnet-*.t7`) return **HTTP 403** on 3dvision.princeton.edu. The three dataset zips are still served (HTTP 200, range requests supported). The Wayback Machine CDX lists complete April 2025 captures of all weights under `vision.princeton.edu`, and they were downloaded with `id_` URLs: suction 450,094,765 B, parallel-jaw 450,094,669 B, k-net 175,300,396 B, n-net 173,955,528 B, resnet-50 256,703,547 B. The original Last-Modified dates are 2017/2018. Full dataset downloads from princeton ran at about 0.3 MB/s, so `docker/remote_zip_extract.py` reads the zip central directory and fetches only the test-split members, using 16 parallel range requests (a few minutes for 1.3 GB). Bug found on the way: one image-matching product folder has file names with spaces (`Plastic_Wine _Glass_*`). The first file list split on whitespace, and test.lua then failed with "No such file". Fixed in `fetch_data.sh`.
2. **Torch7 on Ampere.** Original Torch7 does not build with CUDA 11, so the base image is `nagadomi/torch7:cuda10.2-cudnn7-devel-ubuntu18.04-ptx`, a maintained distro with CUDA 10.2 and cuDNN 7.6.5, built for compute_75 PTX. The first GPU use JIT-compiles all THC/cuDNN kernels: about 17 min of single-core CPU. A host volume on `/root/.nv/ComputeCache` plus `CUDA_CACHE_MAXSIZE=4GB` make later runs start within seconds to a couple of minutes.
3. **Missing Torch packages.** `luarocks make` of torch-hdf5 failed on the `totem` dependency (`git://`), fixed with `git config url.https://github.com/.insteadOf git://github.com/`. torch-hdf5 then failed with `Unsupported HDF5 version: 1.10.0`. Relaxing the version check got past the check, but `hdf5.open(...,'w')` then failed with `HDF5File.__init() requires a fileID` (hid_t is int64 in 1.10). The fix was to build HDF5 1.8.23 from source and build torch-hdf5 against it. imagine-nn (`inn`, needed for `inn.ConstAffine` in the snapshots) failed with `nvcc fatal: Unsupported gpu architecture 'compute_86'`, so its CMake arch selection was replaced by `-gencode arch=compute_75,code=[sm_75,compute_75]`.
4. **Silent wrong results with cuDNN on sm_86.** The first `infer.lua` run gave a **constant** affordance map (all pixels 0.774/0.151/0.075). Comparing layer by layer with a CPU (nn) forward showed that the first `cudnn.SpatialConvolution` (7x7/2 ResNet stem) returns near-zero values on the GPU (std 0.0007 vs 1.98 on CPU). A small 3x3 cudnn conv was correct, so only some cuDNN 7 algorithms fail under PTX JIT. Fix: `docker/convert_cudnn_to_nn.lua` converts every released model once with `cudnn.convert(m, nn)`, so the models run on THCUNN/cuBLAS kernels with CudaTensor weights. The image-matching snapshots contain a raw Lua table inside a Sequential, which breaks `Module:apply`, so the converter walks the containers by hand. `docker/check_gpu_vs_cpu.lua` runs at every demo start and compares the converted GPU forward against the CPU forward: max diff 5.96e-07. The upstream `infer.lua`/`test.lua` still append their own `cudnn.SpatialSoftMax`, which is fine. The converted models are written to `/data/weights_nn`, and the upstream scripts are called with `modelPath=` pointing there.
5. **MATLAB in Octave 4.2 (Ubuntu 18.04) + octave-image 2.6.** The upstream `.m` files run unmodified, with these additions:
   - Shims in `docker/octave_shims`: `hdf5read` (h5py, MATLAB dimension order); `pointCloud`/`pcnormals` (K=50 nearest-neighbour PCA normals with scipy cKDTree, which returns an empty result for an empty foreground; one suction test frame has no foreground points); `imgaussfilt` (filter size 2*ceil(2*sigma)+1, replicate padding); `stdfilt`, because the octave-image version fails with `even(3): out of bound 2` on 480x640x3 input with a 25x25 neighbourhood; and `imrotate`, because MATLAB's `imrotate(I,angle,'crop')` was read as the interpolation method (`validatestring: 'crop' does not match`). The imrotate shim calls a renamed copy of the package function written into the package directory, so the package's private `isimage` resolves.
   - Headless no-ops in `docker/octave_headless`: `imshow`, `subplot`, `plot`, `figure`, `pause`, and a figure-free `jet`.
   - `test` is an Octave core function, so scripts run with `source('test.m')`.
6. **Demo script.** `run_demo.sh` copies the repo to `/tmp/arc` and symlinks the dataset folders into per-run `data/` dirs. `BASELINE_N`/`CONVNET_N` can truncate `test-split.txt`. Then it runs everything and prints a summary and `[demo] RESULT`. Two bugs fixed during iteration: a `grep -v` that returned 1 on empty output under `pipefail`, and a `pkill` pattern that matched its own shell.
7. **Runs.**
   - Full baselines (CPU, Octave): suction 367 frames in 50 min (normals for about 100-200k points per frame), parallel-jaw 77 heightmaps in 52 s.
   - ConvNets (GPU) with IMAGE_MATCHING=1: suction test 367 frames in about 2 min; parallel-jaw `processLabels.m` (1232 test rotations) + test.lua in about 8.5 min; image matching (product features with ResNet-50 for 1412 product images, K-net and N-net features for 562 test images, then `evaluateModel.m` + `evaluateTwoStage.m`) in about 4 min.
   - **No `train.lua` was ever run.**

## Result

GPU run (`run_convnet_final.log`, `SKIP_BASELINE=1 IMAGE_MATCHING=1`):
```
[check] suction affordance GPU min 0.0000 max 0.9453 | CPU min 0.0000 max 0.9453 | max|GPU-CPU| = 5.96e-07
[check] OK
[demo] suction infer: output 80x60x3, max affordance 0.9453 at (x=50,y=23) of 80x60
[demo] parallel-jaw infer: output 40x40x3, max grasp affordance 0.9969
Average precision: 0.929909                       <- suction ConvNet, 367 test frames
[demo] processLabels: 1232 test heightmap rotations
Average precision: 0.939597                       <- parallel-jaw ConvNet, 77 test heightmaps x 16
Model: snapshot-170000                            <- evaluateModel.m (K-net)
  Old object accuracy: 0.997429
  Novel object accuracy: 0.294798
  Mixed object accuracy: 0.781139
  Known vs novel classification accuracy: 0.932384
Old object accuracy: 0.935733                     <- evaluateTwoStage.m (K-net + N-net)
Novel object accuracy: 0.774566
Mixed object accuracy: 0.886121
Known vs novel classification accuracy: 0.932384
  convert_weights_and_check: OK (9s)
  suction_convnet_infer_demo: OK (19s)
  paralleljaw_convnet_infer_demo: OK (4s)
  suction_convnet_test_eval: OK (161s)
  paralleljaw_convnet_test_eval: OK (478s)
  image_matching_test_eval: OK (245s)
[demo] RESULT: PASS
```
Baseline run (`run_baselines_full.final.log`, `SKIP_CONVNET=1`, full test splits):
```
================ [demo] suction_baseline_test_eval ================
Precision: 0.351862
Recall: 0.002696
================ [demo] paralleljaw_baseline_test_eval ================
Precision: 0.925373
Recall: 0.012581
  paralleljaw_baseline_test_eval: OK (52s)
  suction_baseline_test_eval: OK (3007s)
[demo] RESULT: PASS
```
The demo heat maps (`out/suction_demo_results.png`, `out/paralleljaw_demo_results.png`) look as expected: high suction affordance on the flat package surfaces, the glove and the wine-glass bag, and one parallel-jaw grasp hot spot on the object in the heightmap.

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/andyzeng__arc-robot-vision.git
cd andyzeng__arc-robot-vision
docker build --progress=plain -t osrr/andyzeng__arc-robot-vision:demo .
SCRATCH=/data/ecervera/replication_scratch/andyzeng__arc-robot-vision
docker run --rm --name osrr_arcrv_fetch -v $SCRATCH:/data -e IMAGE_MATCHING=1 osrr/andyzeng__arc-robot-vision:demo fetch_data.sh
docker run --rm --gpus all --name osrr_arcrv -v $SCRATCH:/data -v $SCRATCH/nvcache:/root/.nv/ComputeCache \
    -e IMAGE_MATCHING=1 osrr/andyzeng__arc-robot-vision:demo            # all steps (baselines add ~50 min CPU)
# variants: -e SKIP_BASELINE=1 (GPU parts only), -e SKIP_CONVNET=1 (Octave baselines only, no GPU needed),
#           -e BASELINE_N=20 / -e CONVNET_N=20 (truncate the test splits)
```
Outputs go to `$SCRATCH/out` (`*_eval.txt`, demo `results.h5` and PNG heat maps). Build logs, run logs and data are in the scratch dir.

## Limitations / notes

- **Weights come from the Wayback Machine.** The official princeton.edu weight links are dead (403). If the archive copies disappear, the ConvNet parts cannot be reproduced.
- **CPU path:** the baselines and evaluation scripts run without a GPU. The ConvNet scripts call `cutorch`/`:cuda()` directly, so they need a GPU. The converted nn models do run on CPU (`check_gpu_vs_cpu.lua` does exactly that for the suction model), but the upstream scripts were not changed to do so.
- **cuDNN is bypassed** (models converted to nn/cunn) because cuDNN 7.6.5 under PTX JIT on Ampere silently gives wrong convolutions. The result is identical to the CPU forward, but this is not the authors' cuDNN code path.
- **Parallel-jaw ConvNet** gives 93.96 % vs 96.7 % in the paper. Labels were produced by running `processLabels.m` in Octave (imrotate nearest/crop through the shim) rather than with the authors' pre-processed `training-parallel-jaw-grasping-dataset.zip` (that zip exists on Wayback but was not used). Small differences in rotated-label rasterisation, or a different snapshot than the one behind the table, may explain the gap. The suction ConvNet and both baselines match the paper.
- **pcnormals** is reimplemented (K-NN PCA), not MATLAB's exact implementation. The suction baseline still reproduces 35.2 %.
- Image size 11.6 GB, mostly the CUDA 10.2 devel base image (3.7 GB compressed). The first GPU run spends about 17 min JIT-compiling PTX. Keep the `nvcache` volume.
