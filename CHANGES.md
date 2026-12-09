# Realtime Surveillance 1.3

- `experiments/label_overlap_replay.py`: analysis of the multiple bag tracks and overlapping labels in Figures 6 and 12. The application's abandoned object module (`PersistentTracker`, `OwnershipLogic`, default settings) is replayed on the YOLOv8m detections of every frame of ABODA `video1.avi`, and the labels are placed in the application's drawing order and geometry. It reports how many track ids the bag receives, whether the alarmed track is still live while the banner is shown, and how often the DETACHED / ABANDONED label is readable. Input `experiments/results/video1_dets_s1.npz` (detection boxes only, the video is not included), output `experiments/results/label_overlap_replay.json`.
- No change to the application (`app/`): it behaves exactly as in 1.2, and `app.__version__` stays `1.2.0`.

# Realtime Surveillance 1.2

- Optional English interface (`python run.py --lang en`, `app/utils/i18n.py`): Qt texts, status/log messages, on-frame labels and alarm texts are translated at run time; processing is unchanged.
- `experiments/`: article figures as vector PDF + 600 dpi PNG with Arial/Helvetica (`chartstyle.save`); new `fig_components.py` (Figures 8, 10, 11, 13 from the component result files in `paper_data/`), `live_benchmark.py` (live measurement of the scheduling modes: FPS, processed/dropped frames, per-module mean/p95 time, CPU, memory, GPU) and `plan_timing.py` (planner run time); `fig_roc.py` can redraw Figure 9 from `results/roc_points.json`.
- ORCID iDs of both authors in `CITATION.cff`.
- `app/core/scheduler.py`: `response_time_s()` now uses the same formula as `experiments/sched_eval.py` and Equation 8 of the paper (R = c + P + Δt; c = P for the weapon, max(1 s, 2P) for the anomaly, 5 s for the abandoned object, 0 for the face). The function is not called by the GUI, so the application's behaviour and all results are unchanged.
- Citation files (`CITATION.cff`, README "Citation" section) and links between the six repositories added.
- Component repositories: third-party datasets removed from the repositories and their history; README "Data" sections with download links added; hard-coded local paths replaced with relative paths.

# Realtime Surveillance 1.1

## Per-module λ scheduler (`app/core/scheduler.py`)

Each enabled module gets λ_i = (Δt_i, k_i, φ_i): measured module time in milliseconds, its own frame skip, and a phase offset.

The plan must satisfy U = Σ Δt_i / (k_i + 1) ≤ 1000 / target FPS. While the load is over budget, the scheduler raises k on the module that cuts the most load, up to that module's K_max.

Default Δt values are Apple M4 measurements: anomaly 49, weapon 55, abandoned 31, face detection 83, face matching 46 ms. Default K_max: anomaly 3, weapon 6, abandoned 19, face 5. Abandoned K_max stops at 19 because k = 29 in the ABODA experiment reduced true alarms and bag coverage.

Δt is updated at runtime with an exponential average (α = 0.2). The plan is rebuilt when a measurement drifts by more than 25%.

`performance.schedule_mode`:

- `lambda` (default): per-module Δt and k
- `uniform`: every Δt is the maximum Δt, and every module shares one k
- `global`: previous behavior, all modules on the same frame via `frame_skip`

The settings panel has a “real-time scheduling (λ = Δt, k)” group: mode, target FPS, adaptive Δt, per-module Δt and K_max, and a live plan preview. The video panel shows which modules ran on the current frame.

## Abandoned object 1.1

The 1.0 app did not match the method that was evaluated (one ByteTrack, ownership by the nearest person, 80/150 px, confidence 0.30) and alarmed on only one or two ABODA videos. 1.1 uses the ownership logic from the abandoned-object project:

- Separate `PersistentTracker` instances for people and bags. Unmatched tracks stay at their last position for `persist_seconds` (6 s).
- `OwnershipLogic` is tied to the owner id. The state becomes DETACHED when the owner track is lost or the separation distance is exceeded, then ABANDONED after 5 s.
- Distance thresholds are fractions of the frame diagonal: `ownership_distance_frac` 0.139 and `detach_distance_frac` 0.208.
- `conf_threshold` 0.20, `init_seconds` 3.0.

If an older `settings.json` still has `abandoned.conf_threshold = 0.3`, set it to 0.2. Missing keys are filled from the defaults when a settings file is loaded.

## Turkish text in images

OpenCV `putText` printed Turkish characters as question marks. Overlay and alarm images are now drawn with Pillow and a Unicode font. If no font is found, the text is folded to ASCII. `Pillow` is listed in `requirements.txt`.

## Other

- `face_match.py` exposes `gallery_size()`, and the 0.50 threshold docstring cites the LFW operating point.
- `worker.py` logs the λ plan at startup.
- `settings.json` includes the new scheduler fields.

Weights are not in this update. They stay in `models/`.
