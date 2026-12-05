#!/bin/bash
# Headless demo / evaluation of arc-robot-vision (replication helper, not upstream).
# Expects fetch_data.sh output in /data (weights/, suction/data, paralleljaw/data,
# optionally imagematching/data). Writes outputs to /data/out/. Never trains.
#
# Env: SKIP_CONVNET=1     skip all Torch7 ConvNet steps
#      SKIP_BASELINE=1    skip the Octave baselines
#      BASELINE_N=<n>     run the baselines on the first n test samples only (default: all)
#      CONVNET_N=<n>      run ConvNet test.lua on the first n test samples only (default: all)
#      IMAGE_MATCHING=1   also run k-net / n-net image matching test + evaluation
set -o pipefail
D=${DATA:-/data}; W=$D/weights; OUT=$D/out; mkdir -p $OUT
SRC=/opt/arc-robot-vision; WORK=/tmp/arc; rm -rf $WORK; cp -r $SRC $WORK; rm -rf $WORK/.git
SHIMS="warning('off','all'); pkg load image; addpath('$SRC/docker/octave_shims'); addpath('$SRC/docker/octave_headless');"
filt() { grep -vE "$1" || true; }  # line filter that does not fail on empty output
oct() { octave-cli --no-gui --norc -q --eval "$SHIMS $1"; }
declare -A RES; FAILS=0; OKS=0
step() { local name=$1; shift; echo; echo "================ [demo] $name ================"
         local t0=$(date +%s); if "$@"; then RES[$name]="OK ($(( $(date +%s)-t0 ))s)"; OKS=$((OKS+1));
         else RES[$name]="FAIL"; FAILS=$((FAILS+1)); fi; }

# per-run data dir: symlink every dataset folder, own (optionally truncated) split file
mkdata() { # $1 = src data dir, $2 = dst, $3 = N (or empty)
  mkdir -p $2; for f in $1/*; do [ "$(basename $f)" = test-split.txt ] || ln -sfn $f $2/; done
  if [ -n "$3" ]; then head -n $3 $1/test-split.txt > $2/test-split.txt; else cp $1/test-split.txt $2/; fi; }

nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader 2>/dev/null || echo "[demo] no GPU visible"

# ---------------------------------------------------------------- ConvNets
# cudnn.SpatialConvolution (cuDNN 7.6.5 via PTX JIT on sm_86) returns garbage for the
# ResNet stem, so all released models are converted once to nn/cunn modules (WN=/data/weights_nn)
WN=$D/weights_nn
convert_weights() {
  mkdir -p $WN; cd $SRC/docker
  for f in suction-based-grasping-snapshot-10001.t7 parallel-jaw-grasping-snapshot-20001.t7; do
    [ -s $WN/$f ] || th convert_cudnn_to_nn.lua $W/$f $WN/$f || return 1; done
  if [ "$IMAGE_MATCHING" = 1 ]; then
    [ -s $WN/resnet-50.t7 ] || th convert_cudnn_to_nn.lua $W/resnet-50.t7 $WN/resnet-50.t7 || return 1
    for z in k-net:snapshots-with-class/snapshot-170000.t7 n-net:snapshots-no-class/snapshot-8000.t7; do
      t=${z#*:}; mkdir -p $WN/$(dirname $t)
      [ -s $WN/$t ] || { unzip -oq $W/${z%%:*}.zip -d /tmp/unz && th convert_cudnn_to_nn.lua /tmp/unz/$t $WN/$t; } || return 1
    done
  fi
  th check_gpu_vs_cpu.lua $WN/suction-based-grasping-snapshot-10001.t7
}
suction_infer() {
  cd $WORK/suction-based-grasping/convnet
  modelPath=$WN/suction-based-grasping-snapshot-10001.t7 th infer.lua || return 1
  oct "source('visualize.m'); r=hdf5read('demo/results.h5','results'); r=permute(r,[2,1,3,4]); a=r(:,:,2); [m,i]=max(a(:)); [y,x]=ind2sub(size(a),i); printf('[demo] suction infer: output %dx%dx%d, max affordance %.4f at (x=%d,y=%d) of 80x60\n',size(r,2),size(r,1),size(r,3),m,x,y);" || return 1
  cp demo/results.h5 $OUT/suction_demo_results.h5; cp results.png $OUT/suction_demo_results.png; cp normals.png $OUT/suction_demo_normals.png
}
pj_infer() {
  cd $WORK/parallel-jaw-grasping/convnet
  modelPath=$WN/parallel-jaw-grasping-snapshot-20001.t7 th infer.lua || return 1
  oct "source('visualize.m'); r=hdf5read('demo/results.h5','results'); r=permute(r,[2,1,3,4]); a=r(:,:,2); printf('[demo] parallel-jaw infer: output %dx%dx%d, max grasp affordance %.4f\n',size(r,2),size(r,1),size(r,3),max(a(:)));" || return 1
  cp demo/results.h5 $OUT/paralleljaw_demo_results.h5; [ -f results.png ] && cp results.png $OUT/paralleljaw_demo_results.png; true
}
suction_eval() {
  cd $WORK/suction-based-grasping; mkdata $D/suction/data data $CONVNET_N; cd convnet
  modelPath=$WN/suction-based-grasping-snapshot-10001.t7 th test.lua 2>&1 | filt "^Testing: " || return 1
  oct "source('evaluate.m')" | filt "^Testing: " | tee $OUT/suction_convnet_eval.txt; grep -q "Average precision" $OUT/suction_convnet_eval.txt
}
pj_eval() {
  cd $WORK/parallel-jaw-grasping; mkdata $D/paralleljaw/data data $CONVNET_N; cd convnet
  oct "source('processLabels.m')" > /dev/null || return 1
  echo "[demo] processLabels: $(wc -l < training/test-processed-split.txt) test heightmap rotations"
  if [ -n "$CONVNET_N" ]; then # keep the processed test split consistent with the truncated test-split.txt
    head -n $((CONVNET_N*16)) training/test-processed-split.txt > t && mv t training/test-processed-split.txt; fi
  modelPath=$WN/parallel-jaw-grasping-snapshot-20001.t7 th test.lua 2>&1 | filt "^Testing: " || return 1
  oct "source('evaluate.m')" | filt "^Testing: " | tee $OUT/paralleljaw_convnet_eval.txt; grep -q "Average precision" $OUT/paralleljaw_convnet_eval.txt
}
image_matching() {
  cd $WORK/image-matching; ln -sfn $D/imagematching/data data; ln -sfn $WN/resnet-50.t7 resnet-50.t7
  mkdir -p snapshots-with-class snapshots-no-class
  ln -sfn $WN/snapshots-with-class/snapshot-170000.t7 snapshots-with-class/; ln -sfn $WN/snapshots-no-class/snapshot-8000.t7 snapshots-no-class/
  trainMode=1 snapshotsFolder=snapshots-with-class snapshotName=snapshot-170000 th test.lua 2>&1 | filt "^(Testing|Generating)" || return 1
  trainMode=2 snapshotsFolder=snapshots-no-class snapshotName=snapshot-8000 th test.lua 2>&1 | filt "^(Testing|Generating)" || return 1
  oct "source('evaluateModel.m')" | tee $OUT/imagematching_knet_eval.txt
  oct "source('evaluateTwoStage.m')" | tee $OUT/imagematching_twostage_eval.txt; grep -qi "accuracy" $OUT/imagematching_twostage_eval.txt
}

# ---------------------------------------------------------------- baselines (Octave)
suction_baseline() {
  cd $WORK/suction-based-grasping; rm -rf data; mkdata $D/suction/data data $BASELINE_N; cd baseline
  oct "source('test.m')" | filt "^Testing: " || return 1
  oct "source('evaluate.m')" | tee $OUT/suction_baseline_eval.txt; grep -q "Precision" $OUT/suction_baseline_eval.txt
}
pj_baseline() {
  cd $WORK/parallel-jaw-grasping; rm -rf data; mkdata $D/paralleljaw/data data $BASELINE_N; cd baseline
  oct "source('test.m')" | filt "^Testing: " || return 1
  oct "source('evaluate.m')" | filt "^Testing: " | tee $OUT/paralleljaw_baseline_eval.txt; grep -q "Precision" $OUT/paralleljaw_baseline_eval.txt
}

if [ "$SKIP_CONVNET" != 1 ]; then
  step convert_weights_and_check convert_weights
  step suction_convnet_infer_demo suction_infer
  step paralleljaw_convnet_infer_demo pj_infer
  step suction_convnet_test_eval suction_eval
  step paralleljaw_convnet_test_eval pj_eval
  [ "$IMAGE_MATCHING" = 1 ] && step image_matching_test_eval image_matching
fi
if [ "$SKIP_BASELINE" != 1 ]; then
  step suction_baseline_test_eval suction_baseline
  step paralleljaw_baseline_test_eval pj_baseline
fi

echo; echo "================ [demo] summary ================"
for k in "${!RES[@]}"; do echo "  $k: ${RES[$k]}"; done
for f in $OUT/*_eval.txt; do [ -f $f ] && echo "  $(basename $f .txt): $(grep -iE 'precision|recall|accuracy' $f | tr -s ' \n' ' ')"; done
if [ $FAILS = 0 ] && [ $OKS -gt 0 ]; then echo "[demo] RESULT: PASS"; elif [ $OKS -gt 0 ]; then echo "[demo] RESULT: PARTIAL"; exit 1; else echo "[demo] RESULT: FAIL"; exit 1; fi
