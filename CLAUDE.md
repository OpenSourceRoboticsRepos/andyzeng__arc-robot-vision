# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Perception code from the MIT-Princeton ARC 2017 stow-task entry, published as the ICRA 2018 paper "Robotic Pick-and-Place of Novel Objects in Clutter with Multi-Affordance Grasping and Cross-Domain Image Matching" (Zeng et al.). It has three independent parts. Each has Torch7/Lua ConvNets (train/test/infer) and MATLAB scripts (pre/post-processing, evaluation, non-learned baselines):

- `suction-based-grasping/`: FCN (two ResNet-101 trunks, RGB and depth, fused by 1x1 convs plus bilinear upsampling) that predicts pixel-wise suction affordance on a 640x480 RGB-D image. Output is 3 channels at 1/8 resolution (80x60): softmax over {neg, pos, ignore}, and channel 2 is the affordance. `baseline/` is the non-learned baseline: variance of point-cloud surface normals (`pcnormals`, K=50) inside the background-subtracted foreground. `external/bxf` is a depth hole-filling helper; it is only referenced in commented-out code.
- `parallel-jaw-grasping/`: the same FCN on 320x320 orthographic RGB-D **heightmaps** (`convnet/getHeightmap.m`). It predicts horizontal grasps; 16 rotations of the input cover all angles. `convnet/processLabels.m` turns the raw dataset (heightmaps plus two-point grasp labels) into `convnet/training/{color,depth,label,label-aug}` with 16 rotations per sample and `test-processed-split.txt` (every 5th sample). `baseline/` is a brute-force "hill" detector for antipodal and flush grasps on the heightmap.
- `image-matching/`: two-stream ResNet-50 that embeds observed images and product images into 2048-D features for nearest-neighbour recognition. K-net (`trainMode=1`, `snapshots-with-class/snapshot-170000`) and N-net (`trainMode=2`, `snapshots-no-class/snapshot-8000`). For modes 1-3, `DataLoader.lua` computes product-image features with an ImageNet `resnet-50.t7`. `evaluateModel.m` and `evaluateTwoStage.m` compute 1-vs-20 recognition accuracy.

There is no build system, no tests and no CI. Scripts use relative paths: run them from their own directory, with the dataset at `../data` (grasping) or `data/` (image matching) and the `.t7` weights in the current directory. Lua options are overridden through environment variables, e.g. `modelPath=<x.t7> th test.lua`.

## Run (upstream workflow, README)

```bash
cd suction-based-grasping/convnet && th infer.lua          # demo/test-image.* -> demo/results.h5 ; matlab: visualize
th test.lua                                                # ../data test split -> evaluation-results.h5 ; matlab: evaluate
cd ../baseline   # matlab: test; evaluate
cd parallel-jaw-grasping/convnet  # matlab: processLabels ; th test.lua ; matlab: evaluate
cd image-matching && trainMode=1 snapshotsFolder=snapshots-with-class snapshotName=snapshot-170000 th test.lua  # matlab: evaluateModel / evaluateTwoStage
```
`train.lua` files exist for all three parts. **Do not run training** (out of scope for the replication).

Requirements: Torch7 with cutorch, cunn, cudnn, nnx, image, optim, threads, hdf5 (deepmind) and inn (imagine-nn, used by `modelUtils.lua`), plus MATLAB 2015b+ (Image Processing and Computer Vision toolboxes: `imgaussfilt`, `stdfilt`, `pointCloud`, `pcnormals`, `hdf5read`).

## Data / weights

The README links `http://3dvision.princeton.edu/projects/2017/arc/downloads/...`. As of 2026-12 the **weights** (`*-snapshot-*.t7`, `k-net.zip`, `n-net.zip`, `resnet-*.t7`) return **HTTP 403**. The Wayback Machine has copies (2025-04, `vision.princeton.edu` URLs). The three dataset zips still download from princeton.edu (1.6 GB, 0.7 GB, 4.6 GB). `docker/fetch_data.sh` fetches the weights from Wayback and extracts only the test-split members of the zips over HTTP range requests (`docker/remote_zip_extract.py`).

## Docker

`Dockerfile` (usage in its header) starts from `nagadomi/torch7:cuda10.2-cudnn7-devel-ubuntu18.04-ptx`, an unofficial maintained Torch7 distro. Original Torch7 cannot be built with a CUDA that knows sm_86, so on RTX 30xx the kernels are **JIT-compiled from compute_75 PTX** by the driver on first use. That takes many minutes, so mount a host directory on `/root/.nv/ComputeCache` (the image sets `CUDA_CACHE_MAXSIZE=4GB`). On top of the base image the Dockerfile adds HDF5 1.8.23 built from source plus torch-hdf5 (torch-hdf5 fails with Ubuntu's HDF5 1.10, where hid_t is int64), inn (arch pinned to sm_75 + PTX), and Octave 4.2 + octave-image.

**cuDNN is bypassed.** On sm_86 the cuDNN 7.6.5 conv of the ResNet stem silently returns garbage (constant affordance maps). `run_demo.sh` therefore first converts every released model with `docker/convert_cudnn_to_nn.lua` (`cudnn.convert(m, nn)`, done by a hand-written container walk because the image-matching snapshots contain a raw table) into `/data/weights_nn`. It then checks GPU against CPU with `docker/check_gpu_vs_cpu.lua` (max diff about 6e-7) and passes `modelPath=` / symlinks pointing at the converted files to the upstream scripts.

The MATLAB code runs **unmodified** under Octave through shims:
- `docker/octave_shims/`: `hdf5read` (via h5py), `pointCloud`/`pcnormals` (K-NN PCA normals via scipy cKDTree, `pcnormals_knn.py`), `imgaussfilt`, `stdfilt` (the octave-image 2.6 version fails on 3-D input), and `imrotate(I,a,'crop')` (it calls `imrotate_pkg`, a renamed package copy generated in the Dockerfile).
- `docker/octave_headless/`: no-op `imshow/subplot/plot/figure/...` and a figure-free `jet`.

Run scripts with `source('test.m')`, not `test`, because `test` is an Octave core function.

```bash
docker build --progress=plain -t osrr/andyzeng__arc-robot-vision:demo .
docker run --rm --name osrr_arcrv_fetch -v $SCRATCH:/data osrr/andyzeng__arc-robot-vision:demo fetch_data.sh   # IMAGE_MATCHING=1 for +1.6 GB
docker run --rm --gpus all --name osrr_arcrv -v $SCRATCH:/data -v $SCRATCH/nvcache:/root/.nv/ComputeCache \
    [-e IMAGE_MATCHING=1] osrr/andyzeng__arc-robot-vision:demo           # run_demo.sh -> "[demo] RESULT: PASS"
docker run --rm --name osrr_arcrv -v $SCRATCH:/data -e SKIP_CONVNET=1 osrr/andyzeng__arc-robot-vision:demo  # CPU-only: baselines
```
`docker/run_demo.sh` copies the repo to `/tmp/arc`, symlinks the dataset folders into a per-run `data/` (and can truncate `test-split.txt` with `BASELINE_N`/`CONVNET_N`), and runs the steps listed in the Dockerfile header. Outputs (`*.h5`, heat-map PNGs, `*_eval.txt`) go to `/data/out`.

<!-- osrr-prebuilt-image -->
- Prebuilt image (instead of building): the fork's GitHub Actions workflow (`.github/workflows/osrr-docker.yml`)
  builds this Dockerfile on every push to `osrr-replication` and publishes it as a public package (linux/amd64):
  `docker pull ghcr.io/opensourceroboticsrepos/andyzeng__arc-robot-vision:demo`
  `docker tag ghcr.io/opensourceroboticsrepos/andyzeng__arc-robot-vision:demo osrr/andyzeng__arc-robot-vision:demo`
  then use the same `docker run` command as above. The demo itself still runs locally (data/GPU as noted above).
