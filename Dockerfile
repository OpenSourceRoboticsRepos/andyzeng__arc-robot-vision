# =============================================================================
# arc-robot-vision (Zeng et al., ICRA 2018)  --  Torch7 (CUDA) + GNU Octave
# =============================================================================
# Replication image (not upstream). Stack:
#   nagadomi/torch7:cuda10.2-cudnn7-devel-ubuntu18.04-ptx  (unofficial maintained
#   Torch7 distro: CUDA 10.2, cuDNN 7.6.5, cutorch/cunn/cudnn/nnx/image/optim/threads,
#   built for <= sm_75 + compute_75 PTX; Ampere (RTX 30xx, sm_86) runs via the
#   driver's PTX JIT -> the first GPU run JIT-compiles for many minutes; mount a
#   cache volume on /root/.nv/ComputeCache to pay that only once)
#   + torch-hdf5 (deepmind) against HDF5 1.8.23 built from source
#   + imagine-nn (inn; built for sm_75 + compute_75 PTX)
#   + GNU Octave 4.2 + octave-image, with shims in docker/octave_shims for
#     MATLAB-only functions (hdf5read, pointCloud/pcnormals, imgaussfilt) and
#     headless no-op plotting in docker/octave_headless.
#
# NO TRAINING is ever run (train.lua is never called).
#
# Pretrained weights and datasets are NOT baked in (the princeton.edu weight
# URLs return 403 since 2025; Wayback Machine copies are used) -- fetch them
# once into a host directory mounted on /data:
#   docker run --rm --name osrr_arcrv_fetch -v $SCRATCH:/data osrr/andyzeng__arc-robot-vision:demo fetch_data.sh
#   (~1.3 GB weights from web.archive.org + ~370 MB test splits of the suction /
#    parallel-jaw datasets extracted remotely from the 3dvision.princeton.edu zips;
#    IMAGE_MATCHING=1 also fetches the image-matching test split, ~1.6 GB)
#
# BUILD (repo root):
#   docker build --progress=plain -t osrr/andyzeng__arc-robot-vision:demo .
#
# RUN (GPU):
#   docker run --rm --gpus all --name osrr_arcrv -v $SCRATCH:/data \
#       -v $SCRATCH/nvcache:/root/.nv/ComputeCache osrr/andyzeng__arc-robot-vision:demo
#   default command = run_demo.sh:
#     1. suction ConvNet infer.lua on the bundled demo RGB-D image (+ heat-map PNG)
#     2. parallel-jaw ConvNet infer.lua on the bundled demo heightmap
#     3. suction ConvNet test.lua + evaluate.m on the dataset test split
#     4. parallel-jaw processLabels.m (Octave) + test.lua + evaluate.m
#     5. both non-learned baselines (Octave test.m + evaluate.m)
#     6. (IMAGE_MATCHING=1) k-net/n-net test.lua + evaluateModel.m / evaluateTwoStage.m
#   ends with "[demo] RESULT: PASS|PARTIAL|FAIL". Env: SKIP_CONVNET=1, SKIP_BASELINE=1,
#   BASELINE_N=<n> (limit baseline test samples), IMAGE_MATCHING=1.
# =============================================================================
FROM nagadomi/torch7:cuda10.2-cudnn7-devel-ubuntu18.04-ptx

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_CACHE_MAXSIZE=4294967296 \
    TERM=xterm

RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget unzip \
        octave octave-image python3-h5py python3-scipy python3-numpy \
    && rm -rf /var/lib/apt/lists/*

# git:// is dead on GitHub; luarocks dependencies (totem) still use it
RUN git config --global url."https://github.com/".insteadOf git://github.com/

# torch-hdf5 only supports HDF5 1.8 (Ubuntu 18.04 ships 1.10, where hid_t is int64
# and hdf5.open() fails with "requires a fileID"): build HDF5 1.8.23 into /opt/hdf5
RUN cd /tmp && wget -q https://github.com/HDFGroup/hdf5/archive/refs/tags/hdf5-1_8_23.tar.gz \
    && tar xzf hdf5-1_8_23.tar.gz && cd hdf5-hdf5-1_8_23 \
    && ./configure --prefix=/opt/hdf5 --enable-shared --disable-fortran --disable-cxx -q \
    && make -j"$(nproc)" >/dev/null && make install >/dev/null && cd / && rm -rf /tmp/hdf5*
RUN cd /tmp && git clone https://github.com/deepmind/torch-hdf5 && cd torch-hdf5 \
    && git checkout b7bc57d \
    && PATH=/opt/hdf5/bin:$PATH HDF5_ROOT=/opt/hdf5 luarocks make hdf5-0-0.rockspec \
    && grep -n HDF5 /root/torch/install/share/lua/5.1/hdf5/config.lua \
    && cd / && rm -rf /tmp/torch-hdf5

# imagine-nn (inn): its arch auto-detection picks unsupported compute_86; pin sm_75 + PTX
RUN cd /tmp && git clone https://github.com/szagoruyko/imagine-nn && cd imagine-nn \
    && git checkout 6fed930 \
    && sed -i 's/^  SELECT_NVCC_ARCH_FLAGS(NVCC_FLAGS_EXTRA)/  SET(NVCC_FLAGS_EXTRA -gencode arch=compute_75,code=sm_75 -gencode arch=compute_75,code=compute_75)/' CMakeLists.txt \
    && luarocks make inn-1.0-0.rockspec && cd / && rm -rf /tmp/imagine-nn

COPY . /opt/arc-robot-vision
# renamed copy of octave-image's imrotate (kept in the package dir so its private/
# helpers resolve) for the imrotate(I,angle,'crop') shim in docker/octave_shims
RUN sed 's/^function \[imgPost, H, valid\] = imrotate (/function [imgPost, H, valid] = imrotate_pkg (/' \
        /usr/share/octave/packages/image-2.6.2/imrotate.m > /usr/share/octave/packages/image-2.6.2/imrotate_pkg.m \
    && grep -q "= imrotate_pkg (" /usr/share/octave/packages/image-2.6.2/imrotate_pkg.m
RUN chmod +x /opt/arc-robot-vision/docker/*.sh \
    && ln -s /opt/arc-robot-vision/docker/run_demo.sh /usr/local/bin/run_demo.sh \
    && ln -s /opt/arc-robot-vision/docker/fetch_data.sh /usr/local/bin/fetch_data.sh

WORKDIR /opt/arc-robot-vision
CMD ["run_demo.sh"]
