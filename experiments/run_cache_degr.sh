#!/bin/bash
# Degraded cache: stride 10 (3 analyses/s), YOLOv8m, conf 0.10
cd "$(dirname "$0")" && mkdir -p cache
for flt in snow fog lowlight rotate; do
 for i in 4 1 3 2 9 10 5 11 7 8 6; do
  [ -f cache/${flt}_video$i.npz ] && continue
  python3 cache_dets.py data/aboda/video$i.avi cache/${flt}_video$i.npz --stride 10 --model ../models/abandoned/yolov8m.pt --conf 0.10 --degrade $flt >> cache/degr.log 2>&1
 done
done
echo ALLDONE >> cache/degr.log
