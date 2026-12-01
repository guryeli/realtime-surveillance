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
| `fig_*.py`, `chartstyle.py` | Figures 9 and 15–18 (`fig/`). |
| `verify_alarms.py` | Montage of v1.1 alarm frames for visual verification. |

## Order
```bash
./run_cache_base.sh && ./run_cache_degr.sh        # ~2–3 h on a 2-core CPU
python summarize.py && python ext_metrics.py && python sched_eval.py && python lfw_extra.py
python fig_bright.py && python fig_ksweep.py && python fig_degr.py && python fig_roc.py
python fig_timeline.py tr fig/timeline_tr.png && python fig_timeline.py en fig/timeline_en.png
```
`results/` contains the outputs used in the article.
