#!/bin/bash
# Second worker: processes rotate and lowlight in reverse order; skips started (partial) or finished files
cd "$(dirname "$0")" && mkdir -p cache
for flt in rotate lowlight; do
 for i in 6 8 7 11 5 10 9 2 3 1 4; do
  [ -f cache/${flt}_video$i.npz ] && continue
  [ -f cache/${flt}_video$i.npz.partial.npz ] && continue
  [ -f cache/${flt}_video$i.lock ] && continue
  touch cache/${flt}_video$i.lock
  python3 cache_dets.py data/aboda/video$i.avi cache/${flt}_video$i.npz --stride 10 --model ../models/abandoned/yolov8m.pt --conf 0.10 --degrade $flt >> cache/degr2.log 2>&1
 done
done
echo ALLDONE >> cache/degr2.log
