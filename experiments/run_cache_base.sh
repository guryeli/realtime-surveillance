#!/bin/bash
# Base (undegraded) cache: stride 5 (6 analyses/s), YOLOv8m
cd "$(dirname "$0")" && mkdir -p cache
for i in 4 1 3 2 9 10 5 11 7 8 6; do
  [ -f cache/base_video$i.npz ] && continue
  python3 cache_dets.py data/aboda/video$i.avi cache/base_video$i.npz --stride 5 --model ../models/abandoned/yolov8m.pt --conf 0.10 >> cache/base.log 2>&1
done
echo ALLDONE >> cache/base.log
