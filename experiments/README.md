# Section 4 experiments — real-time surveillance (λ scheduler, frame skipping, degradations)

Scripts used for Section 4 ("Real-Time Surveillance") of the article. All abandoned-object results are produced with the
application's **own** classes (`app/modules/abandoned.py`: `PersistentTracker`, `OwnershipLogic`) and the application's
**own** scheduler (`app/core/scheduler.py`); only the YOLOv8m inference is cached once and replayed, so the evaluated
system is the deployed system. Detection outcomes are hardware independent; module latencies (Δt) are the Apple M4 (MPS)
measurements of the integrated application.

Run every script from this folder (`experiments/`); the repository root (`..`) must contain `app/` and
`models/abandoned/yolov8m.pt`.

## Data (not included)
| Path | Content | Source |
|---|---|---|
| `data/aboda/video1.avi … video11.avi` | ABODA | https://github.com/kevinlin311tw/ABODA |
| `lfw/arcface.npz`, `lfw/facenet.npz`, `lfw/deepface.npz` | LFW View 2 embeddings | produced by the `face-matching` repository |

## Scripts
| Script | Purpose |
|---|---|
| `cache_dets.py` | Caches YOLOv8m@640 person/bag detections (conf ≥ 0.10) and per-frame sharpness, frame difference and brightness; `--degrade` applies a filter. Resumable. |
| `degrade.py` | Deterministic degradation filters: snow, fog/frosted lens, low light + noise, 10° angle + 12% zoom (rain and blur also defined). |
| `run_cache_base.sh` / `run_cache_degr.sh` / `run_cache_degr2.sh` | Base cache (every 5th frame) and degraded caches (every 10th frame) for the 11 ABODA videos. |
| `replay_aboda.py` | v1.0 abandoned-object logic (previous app version) + frame selection strategies: stride, random, sharpness, motion. |
| `replay_m1.py` | v1.1 abandoned-object logic using the application's own classes. |
| `summarize.py` | All k / strategy / confidence / degradation runs with manual alarm-location verification → `results/aboda.json`. |
| `ext_metrics.py` | Bag coverage, detection retention, k* (Equation 9) and condition-specific λ plans → `results/ext.json`. |
| `sched_eval.py` | Global / single-valued Δt / λ modes in scenarios S1–S3: U, FPS, response times → `results/sched_eval.json`. |
| `lfw_extra.py` | LFW all-pairs ROC (29.6 M impostor pairs), TAR at low FAR, 1:N open-set DIR/FPIR → `results/lfw_extra.json`. |
| `fig_*.py`, `chartstyle.py` | Figures 9 and 15–18 → `fig/Fig9`, `fig/Fig15` … `fig/Fig18` (vector PDF + 600 dpi PNG, Arial/Helvetica; Turkish versions as `*_tr`). `fig_roc.py` uses the LFW embeddings when `lfw/` is present, otherwise the stored curve points `results/roc_points.json`. |
| `fig_components.py` | Figures 8, 10, 11 and 13 (component comparisons, Section 3) from the result files of the component repositories copied to `paper_data/` (see the docstring for the origin of each file). |
| `live_benchmark.py` | Live measurement of the global / single-valued Δt / λ modes with the application's own `FrameProcessor` on a video played in real time: display FPS, processed-frame ratio, dropped frames, per-module mean/p95 time, CPU %, memory, GPU residency (macOS `powermetrics`, with `sudo` and `--gpu`) → `results/live_benchmark.csv`. |
| `plan_timing.py` | Run time of the planner (k values + phase shifts), 1000 repetitions per scenario → `results/plan_timing.json`. |
| `verify_alarms.py` | Montage of v1.1 alarm frames for visual verification. |
| `label_overlap_replay.py` | Multiple bag tracks and overlapping labels in Figures 6 and 12: replays the application's abandoned object module on the YOLOv8m detections of every frame of `video1.avi` (`results/video1_dets_s1.npz`, boxes only) with the application's drawing order and label geometry, 100 runs that differ only in which frames are analysed (start frame r mod 5, step of 4–6 frames from `default_rng(r)`) → `results/label_overlap_replay.json`. |

## Order
```bash
./run_cache_base.sh && ./run_cache_degr.sh        # ~2–3 h on a 2-core CPU
python summarize.py && python ext_metrics.py && python sched_eval.py && python lfw_extra.py
python fig_bright.py && python fig_ksweep.py && python fig_degr.py && python fig_components.py
python fig_roc.py en && python fig_roc.py tr && python fig_timeline.py en && python fig_timeline.py tr
python plan_timing.py 1000
python label_overlap_replay.py --runs 100                                  # ≈ 1 min; uses results/video1_dets_s1.npz
python live_benchmark.py --video data/aboda/video1.avi --gallery path/to/face.jpg --all   # ≈ 7 min, Apple M4 / MPS
```
`results/` contains the outputs used in the article. `results/video1_dets_s1.npz` holds only the cached detection boxes of `video1.avi`
(`python cache_dets.py data/aboda/video1.avi cache/video1_s1.npz --stride 1 --conf 0.10`, reduced to `det_idx`, `det_boxes`, `fps`, `n`); the video itself is not included.
