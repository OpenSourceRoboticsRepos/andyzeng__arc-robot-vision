#!/bin/bash
# Fetch pretrained weights + dataset test splits into /data (mounted host dir).
# Weights: the original 3dvision.princeton.edu/.../downloads/*.t7 and *-net.zip
# return HTTP 403 (checked 2026-12); the Wayback Machine copies (April 2025) are used.
# Datasets: still served by princeton.edu; only the test-split members are
# extracted via HTTP range requests (docker/remote_zip_extract.py).
set -e
D=${DATA:-/data}; mkdir -p $D/weights; cd $D/weights
WB=http://web.archive.org/web
P=https://vision.princeton.edu/projects/2017/arc/downloads
B=https://3dvision.princeton.edu/projects/2017/arc/downloads
X=/opt/arc-robot-vision/docker/remote_zip_extract.py
get() { echo "[fetch] $2"; wget -q -c -O "$2" "$WB/${1}id_/$P/$2" || [ -s "$2" ]; }  # -c: resumes / skips complete
get 20250402015414 suction-based-grasping-snapshot-10001.t7 &
get 20250403195522 parallel-jaw-grasping-snapshot-20001.t7 &
get 20250403045402 k-net.zip &
get 20250402055411 n-net.zip &
[ "$IMAGE_MATCHING" = 1 ] && get 20250402012429 resnet-50.t7 &
wait
ls -l $D/weights

# suction-based grasping: test split only (367 RGB-D frames + backgrounds + labels)
mkdir -p $D/suction
python3 $X $B/suction-based-grasping-dataset.zip $D/suction --prefix data/test-split.txt data/train-split.txt
for d in color-input depth-input color-background depth-background label; do sed "s|^|data/$d/|; s|\$|.png|" $D/suction/data/test-split.txt; done > /tmp/want.txt
sed 's|^|data/camera-intrinsics/|; s|$|.txt|' $D/suction/data/test-split.txt >> /tmp/want.txt
python3 $X $B/suction-based-grasping-dataset.zip $D/suction --names /tmp/want.txt

# parallel-jaw grasping: heightmaps + labels + splits (~45 MB; raw RGB-D frames skipped)
mkdir -p $D/paralleljaw
python3 $X $B/parallel-jaw-grasping-dataset.zip $D/paralleljaw --prefix data/heightmap-color data/heightmap-depth data/label data/test-split.txt data/train-split.txt data/bin-position.txt

if [ "$IMAGE_MATCHING" = 1 ]; then
  mkdir -p $D/imagematching
  python3 $X $B/image-matching-dataset.zip $D/imagematching --prefix data/test-imgs data/test-labels.txt data/test-other-objects-list.txt data/test-product-imgs.txt data/test-product-labels.txt
  python3 $X $B/image-matching-dataset.zip $D/imagematching --list | sed -E 's/^[0-9]+ //' > /tmp/im_list.txt  # names may contain spaces
  grep -E '^data/test-item-data/.*\.png$' /tmp/im_list.txt > /tmp/want_im.txt
  python3 $X $B/image-matching-dataset.zip $D/imagematching --names /tmp/want_im.txt
  # evaluateModel.m only lists the class folder names of data/train-imgs (known objects)
  grep -E '^data/(train-imgs|test-item-data)/' /tmp/im_list.txt | cut -d/ -f2,3 | sort -u | while read c; do mkdir -p "$D/imagematching/data/$c"; done
fi
echo "[fetch] done"
