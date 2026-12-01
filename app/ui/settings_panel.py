"""
Left panel — all settings (camera, performance, 5 modules).

Design: scrollable + accordion (collection of QGroupBox).
"Start" button at the top; below it "Scan Gallery", "Save/Load Settings".
"""
from __future__ import annotations

from pathlib import Path
from typing import List

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..core.scheduler import plan_schedule
from ..core.settings import Settings
from ..utils.device import auto_select, describe, list_devices

_SCHED_MODES = [
    ("lambda", "λ — modül bazlı (Δt, k) (önerilen)"),
    ("uniform", "Tek değerli Δt (en büyük Δt)"),
    ("global", "Global — tüm modüller aynı karede"),
]


class SettingsPanel(QWidget):
    start_clicked = Signal()
    stop_clicked = Signal()
    reload_gallery_clicked = Signal()

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.setMinimumWidth(440)
        self.setMaximumWidth(540)
        self._build()

    # --------------- build --------------- #
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(8, 8, 8, 8)
        outer.setSpacing(6)

        title = QLabel("Realtime Surveillance — Ayarlar")
        f = QFont()
        f.setPointSize(13)
        f.setBold(True)
        title.setFont(f)
        outer.addWidget(title)

        # Start/Stop
        row = QHBoxLayout()
        self.btn_start = QPushButton("▶  Başlat")
        self.btn_start.setStyleSheet(
            "background:#16a34a;color:white;font-weight:bold;padding:8px;"
        )
        self.btn_start.clicked.connect(self.start_clicked.emit)
        self.btn_stop = QPushButton("■  Durdur")
        self.btn_stop.setStyleSheet(
            "background:#dc2626;color:white;font-weight:bold;padding:8px;"
        )
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        self.btn_stop.setEnabled(False)
        row.addWidget(self.btn_start, 1)
        row.addWidget(self.btn_stop, 1)
        outer.addLayout(row)

        # Save/load
        row2 = QHBoxLayout()
        self.btn_save = QPushButton("Ayarları Kaydet")
        self.btn_save.clicked.connect(self._save_settings)
        self.btn_load = QPushButton("Ayarları Yükle")
        self.btn_load.clicked.connect(self._load_settings)
        row2.addWidget(self.btn_save, 1)
        row2.addWidget(self.btn_load, 1)
        outer.addLayout(row2)

        # Scrollable settings
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        body = QWidget()
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)

        v = QVBoxLayout(body)
        v.setSpacing(8)

        self._build_camera_group(v)
        self._build_debug_video_group(v)
        self._build_performance_group(v)
        self._build_anomaly_group(v)
        self._build_weapon_group(v)
        self._build_abandoned_group(v)
        self._build_face_detect_group(v)
        self._build_face_match_group(v)
        v.addStretch(1)

    # --------------- groups --------------- #
    def _build_camera_group(self, parent_layout) -> None:
        cs = self.settings.camera
        gb = QGroupBox("📷 Kamera")
        f = QFormLayout(gb)

        self.cam_index = QSpinBox()
        self.cam_index.setRange(0, 16)
        self.cam_index.setValue(int(cs.source))
        self.cam_index.valueChanged.connect(lambda v: setattr(cs, "source", int(v)))
        f.addRow("Webcam index", self.cam_index)

        self.cam_url = QLineEdit(cs.source_str)
        self.cam_url.setPlaceholderText("RTSP/HTTP URL (opsiyonel, doluysa öncelikli)")
        self.cam_url.textChanged.connect(lambda s: setattr(cs, "source_str", s))
        f.addRow("Veya URL", self.cam_url)

        self.cam_res = QComboBox()
        self.cam_res.addItems(["480p", "720p", "1080p", "native"])
        self.cam_res.setCurrentText(cs.output_resolution)
        self.cam_res.currentTextChanged.connect(
            lambda s: setattr(cs, "output_resolution", s)
        )
        f.addRow("İşlenecek çözünürlük", self.cam_res)

        self.cam_w = QSpinBox(); self.cam_w.setRange(160, 4096); self.cam_w.setValue(cs.target_width)
        self.cam_h = QSpinBox(); self.cam_h.setRange(120, 2160); self.cam_h.setValue(cs.target_height)
        self.cam_w.valueChanged.connect(lambda v: setattr(cs, "target_width", int(v)))
        self.cam_h.valueChanged.connect(lambda v: setattr(cs, "target_height", int(v)))
        row = QHBoxLayout()
        row.addWidget(QLabel("W"))
        row.addWidget(self.cam_w)
        row.addWidget(QLabel("H"))
        row.addWidget(self.cam_h)
        wrap = QWidget(); wrap.setLayout(row)
        f.addRow("Native (resolution=native ise)", wrap)

        self.cam_fps = QSpinBox(); self.cam_fps.setRange(1, 120); self.cam_fps.setValue(cs.fps_cap)
        self.cam_fps.valueChanged.connect(lambda v: setattr(cs, "fps_cap", int(v)))
        f.addRow("FPS cap", self.cam_fps)

        hint = QLabel(
            "<small>Debug’ta yerel video seçilirse webcam/URL yerine o dosya "
            "kaynak olur (öncelik sırası: debug video → URL → webcam).</small>"
        )
        hint.setWordWrap(True)
        f.addRow(hint)

        parent_layout.addWidget(gb)

    def _build_debug_video_group(self, parent_layout) -> None:
        """Feed a local video file into the pipeline like a webcam stream."""
        cs = self.settings.camera
        gb = QGroupBox("🐛  Debug — Video simülasyonu (webcam yerine)")
        f = QFormLayout(gb)

        self.cb_debug_video = QCheckBox(
            "Webcam / RTSP yerine yerel video dosyası kullan"
        )
        self.cb_debug_video.setChecked(cs.debug_video_enabled)
        self.cb_debug_video.toggled.connect(
            lambda on: setattr(cs, "debug_video_enabled", bool(on))
        )
        f.addRow(self.cb_debug_video)

        self.debug_video_path = QLineEdit(cs.debug_video_path)
        self.debug_video_path.setPlaceholderText(
            "/path/to/video.mp4  veya  …/AnomaliDedection/data/videos/…"
        )
        self.debug_video_path.textChanged.connect(
            lambda s: setattr(cs, "debug_video_path", s)
        )
        row = QHBoxLayout()
        row.addWidget(self.debug_video_path, 1)
        btn = QPushButton("Dosya seç…")
        btn.clicked.connect(self._browse_debug_video)
        row.addWidget(btn)
        wrap = QWidget()
        wrap.setLayout(row)
        f.addRow("Video dosyası", wrap)

        self.cb_debug_loop = QCheckBox("Videoyu döngüde oynat (bitince başa sar)")
        self.cb_debug_loop.setChecked(cs.debug_video_loop)
        self.cb_debug_loop.toggled.connect(
            lambda on: setattr(cs, "debug_video_loop", bool(on))
        )
        f.addRow(self.cb_debug_loop)

        self.cb_debug_sync = QCheckBox(
            "Videoyu gerçek zamanlı hızda oynat (yavaş / ağır işlemde ara kareleri at)"
        )
        self.cb_debug_sync.setChecked(cs.debug_video_sync_realtime)
        self.cb_debug_sync.setToolTip(
            "Açıkken kaynak videonun FPS’i ile senkronlanır; inference uzun sürerse "
            "decode edilmeden kare atlanır — ağır yavaş çekim etkisi oluşmaz. "
            "Kapalıyken dosya mümkün olduğunca hızlı okunur (üst sınır yok)."
        )
        self.cb_debug_sync.toggled.connect(
            lambda on: setattr(cs, "debug_video_sync_realtime", bool(on))
        )
        f.addRow(self.cb_debug_sync)

        note = QLabel(
            "<small>OpenCV destekli formatlar: MP4, AVI, MOV … "
            "İşleme çözünürlüğü ve frame skip aynı webcam gibi uygulanır.</small>"
        )
        note.setWordWrap(True)
        f.addRow(note)

        parent_layout.addWidget(gb)

    def _browse_debug_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Debug için video seç",
            str(Path.home()),
            "Video (*.mp4 *.avi *.mov *.mkv *.webm);;Tüm dosyalar (*)",
        )
        if path:
            self.settings.camera.debug_video_path = path
            self.debug_video_path.setText(path)
            self.settings.camera.debug_video_enabled = True
            self.cb_debug_video.setChecked(True)

    def _build_performance_group(self, parent_layout) -> None:
        ps = self.settings.performance
        gb = QGroupBox("⚙️  Performans / Cihaz")
        f = QFormLayout(gb)

        avail = list_devices()
        cpu_ok = "cpu" in avail
        gpu_devs = [d for d in avail if d != "cpu"]
        gpu_ok = bool(gpu_devs)

        self.cb_cpu = QCheckBox(f"CPU mevcut ({'evet' if cpu_ok else 'hayır'})")
        self.cb_cpu.setChecked(ps.use_cpu)
        self.cb_cpu.stateChanged.connect(lambda s: setattr(ps, "use_cpu", bool(s)))
        f.addRow(self.cb_cpu)

        gpu_label = (
            f"GPU mevcut: {', '.join(describe(d) for d in gpu_devs)}"
            if gpu_ok
            else "GPU mevcut: hayır"
        )
        self.cb_gpu = QCheckBox(gpu_label)
        self.cb_gpu.setChecked(ps.use_gpu and gpu_ok)
        self.cb_gpu.setEnabled(gpu_ok)
        self.cb_gpu.stateChanged.connect(lambda s: setattr(ps, "use_gpu", bool(s)))
        f.addRow(self.cb_gpu)

        self.cmb_device = QComboBox()
        self.cmb_device.addItem("auto")
        self.cmb_device.addItems(avail)
        if ps.device in (["auto"] + avail):
            self.cmb_device.setCurrentText(ps.device)
        else:
            self.cmb_device.setCurrentText("auto")
        self.cmb_device.currentTextChanged.connect(
            lambda s: setattr(ps, "device", s)
        )
        f.addRow("Aktif cihaz", self.cmb_device)

        self.sp_skip = QSpinBox()
        self.sp_skip.setRange(0, 10)
        self.sp_skip.setValue(ps.frame_skip)
        self.sp_skip.setToolTip(
            "Yalnızca Global kipte: 0=her frame işle, 1=2 frame'de 1, 2=3 frame'de 1 ..."
        )
        self.sp_skip.valueChanged.connect(lambda v: setattr(ps, "frame_skip", int(v)))
        f.addRow("Frame skip (global)", self.sp_skip)

        self.sp_seed = QSpinBox()
        self.sp_seed.setRange(0, 99999)
        self.sp_seed.setValue(ps.seed)
        self.sp_seed.valueChanged.connect(lambda v: setattr(ps, "seed", int(v)))
        f.addRow("Seed", self.sp_seed)

        parent_layout.addWidget(gb)
        self._build_scheduler_group(parent_layout)

        # Alert group
        gb2 = QGroupBox("🔔  Tespit Kaydı / Alarm")
        f2 = QFormLayout(gb2)
        als = self.settings.alerts

        self.cb_save_jpg = QCheckBox("Tespit anının görselini kaydet (.jpg)")
        self.cb_save_jpg.setChecked(als.save_screenshots)
        self.cb_save_jpg.stateChanged.connect(
            lambda s: setattr(als, "save_screenshots", bool(s))
        )
        f2.addRow(self.cb_save_jpg)

        self.cb_save_json = QCheckBox("Detayları JSON olarak kaydet (.json)")
        self.cb_save_json.setChecked(als.save_json)
        self.cb_save_json.stateChanged.connect(
            lambda s: setattr(als, "save_json", bool(s))
        )
        f2.addRow(self.cb_save_json)

        self.cb_sound = QCheckBox("Alarm sesi çal")
        self.cb_sound.setChecked(als.play_sound)
        self.cb_sound.stateChanged.connect(
            lambda s: setattr(als, "play_sound", bool(s))
        )
        f2.addRow(self.cb_sound)

        self.sp_banner_dur = QDoubleSpinBox()
        self.sp_banner_dur.setRange(1.0, 30.0)
        self.sp_banner_dur.setValue(als.banner_duration_seconds)
        self.sp_banner_dur.valueChanged.connect(
            lambda v: setattr(als, "banner_duration_seconds", float(v))
        )
        f2.addRow("Banner süresi (sn)", self.sp_banner_dur)

        parent_layout.addWidget(gb2)

    # ---- λ SCHEDULER ---- #
    def _build_scheduler_group(self, parent_layout) -> None:
        ps = self.settings.performance
        gb = QGroupBox("⏱  Gerçek zamanlı zamanlama (λ = Δt, k)")
        f = QFormLayout(gb)

        self.cmb_sched = QComboBox()
        for key, label in _SCHED_MODES:
            self.cmb_sched.addItem(label, key)
        idx = max(0, [k for k, _ in _SCHED_MODES].index(ps.schedule_mode)
                  if ps.schedule_mode in [k for k, _ in _SCHED_MODES] else 0)
        self.cmb_sched.setCurrentIndex(idx)
        self.cmb_sched.currentIndexChanged.connect(
            lambda i: (setattr(ps, "schedule_mode", self.cmb_sched.itemData(i)),
                       self._refresh_plan_preview())
        )
        f.addRow("Zamanlama kipi", self.cmb_sched)

        self.sp_target_fps = QDoubleSpinBox()
        self.sp_target_fps.setRange(5.0, 60.0)
        self.sp_target_fps.setSingleStep(5.0)
        self.sp_target_fps.setValue(float(ps.target_fps))
        self.sp_target_fps.setToolTip("Kare bütçesi T = 1000 / hedef FPS (ms)")
        self.sp_target_fps.valueChanged.connect(
            lambda v: (setattr(ps, "target_fps", float(v)), self._refresh_plan_preview())
        )
        f.addRow("Hedef FPS", self.sp_target_fps)

        self.cb_adaptive = QCheckBox("Δt'yi çalışırken ölç ve λ'yı güncelle (adaptif)")
        self.cb_adaptive.setChecked(bool(ps.adaptive_delta_t))
        self.cb_adaptive.toggled.connect(lambda on: setattr(ps, "adaptive_delta_t", bool(on)))
        f.addRow(self.cb_adaptive)

        grid = QGridLayout()
        grid.addWidget(QLabel("<b>Modül</b>"), 0, 0)
        grid.addWidget(QLabel("<b>Δt (ms)</b>"), 0, 1)
        grid.addWidget(QLabel("<b>K<sub>max</sub></b>"), 0, 2)
        rows = [("Anomali", "anomaly", "anomaly"), ("Silah", "weapon", "weapon"),
                ("Terk", "abandoned", "abandoned"), ("Yüz tespit", "face_detect", "face"),
                ("Yüz eşleştirme", "face_match", None)]
        self._dt_spins = {}
        for r, (label, dt_key, k_key) in enumerate(rows, start=1):
            grid.addWidget(QLabel(label), r, 0)
            sp = QDoubleSpinBox(); sp.setRange(1.0, 2000.0); sp.setDecimals(0)
            sp.setValue(float(ps.delta_t_ms.get(dt_key, 50.0)))
            sp.valueChanged.connect(lambda v, k=dt_key: (ps.delta_t_ms.__setitem__(k, float(v)),
                                                         self._refresh_plan_preview()))
            grid.addWidget(sp, r, 1)
            self._dt_spins[dt_key] = sp
            if k_key:
                kp = QSpinBox(); kp.setRange(0, 120)
                kp.setValue(int(ps.max_skip.get(k_key, 0)))
                kp.valueChanged.connect(lambda v, k=k_key: (ps.max_skip.__setitem__(k, int(v)),
                                                            self._refresh_plan_preview()))
                grid.addWidget(kp, r, 2)
            else:
                grid.addWidget(QLabel("<small>yüz tespitiyle</small>"), r, 2)
        wrap = QWidget(); wrap.setLayout(grid)
        f.addRow(wrap)

        self.lbl_plan = QLabel("")
        self.lbl_plan.setWordWrap(True)
        self.lbl_plan.setStyleSheet("color:#1e3a8a;")
        f.addRow(self.lbl_plan)

        hint = QLabel(
            "<small>Her modül kendi periyodunda (k+1 karede bir) ve farklı karelere "
            "kaydırılarak çalışır; ortalama yük Σ Δt/(k+1) ≤ 1000/hedef FPS olacak "
            "şekilde k'lar otomatik seçilir. K<sub>max</sub>: algılamayı bozmayan en "
            "büyük kare atlama.</small>"
        )
        hint.setWordWrap(True)
        f.addRow(hint)
        parent_layout.addWidget(gb)
        self._refresh_plan_preview()

    def _refresh_plan_preview(self) -> None:
        if not hasattr(self, "lbl_plan"):
            return
        ps = self.settings.performance
        tasks = self.settings.active_tasks() or ["anomaly", "weapon", "abandoned", "face"]
        dt = dict(ps.delta_t_ms)
        dt["face_match_active"] = dt.get("face_match", 0.0) if self.settings.face_match.enabled else 0.0
        p = plan_schedule(tasks, dt, ps.max_skip, ps.target_fps, ps.schedule_mode, ps.frame_skip)
        self.lbl_plan.setText(
            "<small>Önizleme (" + ("seçili modüller" if self.settings.active_tasks() else "tüm modüller")
            + "): " + p.summary() + f", tepe {p.peak_load_ms:.0f} ms</small>"
        )

    # ---- ANOMALY ---- #
    def _build_anomaly_group(self, parent_layout) -> None:
        s = self.settings.anomaly
        gb = QGroupBox("🚨  Anomali Tespiti (kalabalık paniği & yoğunluk)")
        gb.setCheckable(True)
        gb.setChecked(s.enabled)
        gb.toggled.connect(lambda b: (setattr(s, "enabled", bool(b)), self._refresh_plan_preview()))
        f = QFormLayout(gb)

        self.an_max_people = QSpinBox(); self.an_max_people.setRange(1, 10000); self.an_max_people.setValue(s.max_expected_people)
        self.an_max_people.valueChanged.connect(lambda v: setattr(s, "max_expected_people", int(v)))
        f.addRow("Üst yoğunluk (toplam kişi)", self.an_max_people)

        self.an_per_cell = QSpinBox(); self.an_per_cell.setRange(1, 1000); self.an_per_cell.setValue(s.max_people_per_cell)
        self.an_per_cell.valueChanged.connect(lambda v: setattr(s, "max_people_per_cell", int(v)))
        f.addRow("Hücre başına üst sınır (hotspot)", self.an_per_cell)

        self.an_speed = QDoubleSpinBox(); self.an_speed.setRange(10.0, 2000.0); self.an_speed.setValue(s.running_speed_pixels_per_sec)
        self.an_speed.valueChanged.connect(lambda v: setattr(s, "running_speed_pixels_per_sec", float(v)))
        f.addRow("Koşma hızı eşiği (px/sn)", self.an_speed)

        self.an_ratio = QDoubleSpinBox(); self.an_ratio.setRange(0.05, 1.0); self.an_ratio.setSingleStep(0.05); self.an_ratio.setValue(s.panic_running_ratio)
        self.an_ratio.valueChanged.connect(lambda v: setattr(s, "panic_running_ratio", float(v)))
        f.addRow("Koşan oran (panik için)", self.an_ratio)

        self.an_min_run = QSpinBox(); self.an_min_run.setRange(1, 100); self.an_min_run.setValue(s.panic_min_runners)
        self.an_min_run.valueChanged.connect(lambda v: setattr(s, "panic_min_runners", int(v)))
        f.addRow("Min koşan kişi", self.an_min_run)

        self.an_min_total = QSpinBox(); self.an_min_total.setRange(1, 200); self.an_min_total.setValue(s.panic_min_total_people)
        self.an_min_total.valueChanged.connect(lambda v: setattr(s, "panic_min_total_people", int(v)))
        f.addRow("Min toplam kişi (panik için)", self.an_min_total)

        self.an_persistence = QDoubleSpinBox(); self.an_persistence.setRange(0.1, 30.0); self.an_persistence.setValue(s.alarm_persistence_seconds)
        self.an_persistence.valueChanged.connect(lambda v: setattr(s, "alarm_persistence_seconds", float(v)))
        f.addRow("Alarm dayanıklılık (sn)", self.an_persistence)

        self.an_cooldown = QDoubleSpinBox(); self.an_cooldown.setRange(0.5, 60.0); self.an_cooldown.setValue(s.alarm_cooldown_seconds)
        self.an_cooldown.valueChanged.connect(lambda v: setattr(s, "alarm_cooldown_seconds", float(v)))
        f.addRow("Cooldown (sn)", self.an_cooldown)

        self.an_conf = QDoubleSpinBox(); self.an_conf.setRange(0.05, 0.95); self.an_conf.setSingleStep(0.05); self.an_conf.setValue(s.conf_threshold)
        self.an_conf.valueChanged.connect(lambda v: setattr(s, "conf_threshold", float(v)))
        f.addRow("YOLO confidence", self.an_conf)

        self.an_iou = QDoubleSpinBox(); self.an_iou.setRange(0.20, 0.95); self.an_iou.setSingleStep(0.05); self.an_iou.setValue(s.iou_threshold)
        self.an_iou.valueChanged.connect(lambda v: setattr(s, "iou_threshold", float(v)))
        f.addRow("YOLO IoU (NMS)", self.an_iou)

        self.an_imgsz = QSpinBox(); self.an_imgsz.setRange(320, 1280); self.an_imgsz.setSingleStep(32); self.an_imgsz.setValue(s.imgsz)
        self.an_imgsz.setToolTip(
            "Inference çözünürlüğü. 960–1280 hızlı/uzak insanda recall artırır; GPU ve ms maliyeti yükselir."
        )
        self.an_imgsz.valueChanged.connect(lambda v: setattr(s, "imgsz", int(v)))
        f.addRow("YOLO imgsz (inference)", self.an_imgsz)

        self.an_maxdet = QSpinBox(); self.an_maxdet.setRange(50, 1000); self.an_maxdet.setSingleStep(50); self.an_maxdet.setValue(s.max_det)
        self.an_maxdet.valueChanged.connect(lambda v: setattr(s, "max_det", int(v)))
        f.addRow("max_det (kalabalık)", self.an_maxdet)

        self.an_hist = QSpinBox(); self.an_hist.setRange(5, 30); self.an_hist.setValue(s.speed_history_maxlen)
        self.an_hist.valueChanged.connect(lambda v: setattr(s, "speed_history_maxlen", int(v)))
        f.addRow("Hız penceresi (kare)", self.an_hist)

        self.an_model = QLineEdit(s.yolo_model)
        self.an_model.setPlaceholderText("yolov8m.pt veya yolov8l.pt …")
        self.an_model.textChanged.connect(lambda t: setattr(s, "yolo_model", t.strip() or "yolov8m.pt"))
        f.addRow("Ağırlık dosyası (models/anomaly/)", self.an_model)

        an_hint = QLabel(
            "<small>Hızlı hareket: önce <b>imgsz↑</b> ve <b>conf↓</b>; gerekirse "
            "<b>yolov8l.pt</b> kopyala. Ultralytics: <code>pip install -U ultralytics</code>. "
            "Çok büyük kare atlama anomali için recall düşürür (K<sub>max</sub>).</small>"
        )
        an_hint.setWordWrap(True)
        f.addRow(an_hint)

        parent_layout.addWidget(gb)

    # ---- WEAPON ---- #
    def _build_weapon_group(self, parent_layout) -> None:
        s = self.settings.weapon
        gb = QGroupBox("🔫  Silah Tespiti")
        gb.setCheckable(True)
        gb.setChecked(s.enabled)
        gb.toggled.connect(lambda b: (setattr(s, "enabled", bool(b)), self._refresh_plan_preview()))
        f = QFormLayout(gb)

        self.we_conf = QDoubleSpinBox(); self.we_conf.setRange(0.05, 0.95); self.we_conf.setSingleStep(0.05); self.we_conf.setValue(s.conf_threshold)
        self.we_conf.valueChanged.connect(lambda v: setattr(s, "conf_threshold", float(v)))
        f.addRow("Confidence eşiği", self.we_conf)

        self.we_iou = QDoubleSpinBox(); self.we_iou.setRange(0.1, 0.95); self.we_iou.setValue(s.iou_threshold)
        self.we_iou.valueChanged.connect(lambda v: setattr(s, "iou_threshold", float(v)))
        f.addRow("IoU", self.we_iou)

        self.we_consec = QSpinBox(); self.we_consec.setRange(1, 10); self.we_consec.setValue(s.min_consecutive_frames)
        self.we_consec.valueChanged.connect(lambda v: setattr(s, "min_consecutive_frames", int(v)))
        f.addRow("Min ardışık analiz (FP↓)", self.we_consec)

        info = QLabel("Model: <b>yolov8l_weapon_best.pt</b> "
                      "(fine-tuned, mAP@50 87.47%, ~114 FPS)")
        info.setWordWrap(True)
        f.addRow(info)

        parent_layout.addWidget(gb)

    # ---- ABANDONED OBJECT ---- #
    def _build_abandoned_group(self, parent_layout) -> None:
        s = self.settings.abandoned
        gb = QGroupBox("🎒  Terk Edilmiş Nesne")
        gb.setCheckable(True)
        gb.setChecked(s.enabled)
        gb.toggled.connect(lambda b: (setattr(s, "enabled", bool(b)), self._refresh_plan_preview()))
        f = QFormLayout(gb)

        self.ab_aban = QDoubleSpinBox(); self.ab_aban.setRange(1.0, 600.0); self.ab_aban.setValue(s.abandonment_seconds)
        self.ab_aban.valueChanged.connect(lambda v: setattr(s, "abandonment_seconds", float(v)))
        f.addRow("Terk edilme süresi (sn)", self.ab_aban)

        self.ab_own = QDoubleSpinBox(); self.ab_own.setRange(2.0, 60.0); self.ab_own.setSingleStep(0.5); self.ab_own.setDecimals(1)
        self.ab_own.setValue(100 * s.ownership_distance_frac)
        self.ab_own.valueChanged.connect(lambda v: setattr(s, "ownership_distance_frac", float(v) / 100))
        f.addRow("Sahip mesafesi (% köşegen)", self.ab_own)

        self.ab_det = QDoubleSpinBox(); self.ab_det.setRange(2.0, 90.0); self.ab_det.setSingleStep(0.5); self.ab_det.setDecimals(1)
        self.ab_det.setValue(100 * s.detach_distance_frac)
        self.ab_det.valueChanged.connect(lambda v: setattr(s, "detach_distance_frac", float(v) / 100))
        f.addRow("Ayrılma mesafesi (% köşegen)", self.ab_det)

        self.ab_persist = QDoubleSpinBox(); self.ab_persist.setRange(0.0, 30.0); self.ab_persist.setValue(s.persist_seconds)
        self.ab_persist.valueChanged.connect(lambda v: setattr(s, "persist_seconds", float(v)))
        f.addRow("Kayıp iz tutma süresi (sn)", self.ab_persist)

        self.ab_conf = QDoubleSpinBox(); self.ab_conf.setRange(0.05, 0.95); self.ab_conf.setSingleStep(0.05); self.ab_conf.setValue(s.conf_threshold)
        self.ab_conf.valueChanged.connect(lambda v: setattr(s, "conf_threshold", float(v)))
        f.addRow("YOLO confidence", self.ab_conf)

        info = QLabel("Model: <b>yolov8m.pt</b> (COCO: person, backpack, "
                      "handbag, suitcase) + kişi/çanta için ayrı ByteTrack; sahip kimliğine bağlı durum makinesi (v1.1)")
        info.setWordWrap(True)
        f.addRow(info)
        parent_layout.addWidget(gb)

    # ---- FACE DETECTION ---- #
    def _build_face_detect_group(self, parent_layout) -> None:
        s = self.settings.face_detect
        gb = QGroupBox("🙂  Yüz Tespiti")
        gb.setCheckable(True)
        gb.setChecked(s.enabled)
        gb.toggled.connect(self._on_face_detect_toggled)
        self._fd_groupbox = gb
        f = QFormLayout(gb)

        self.fd_conf = QDoubleSpinBox(); self.fd_conf.setRange(0.05, 0.95); self.fd_conf.setSingleStep(0.05); self.fd_conf.setValue(s.conf_threshold)
        self.fd_conf.valueChanged.connect(lambda v: setattr(s, "conf_threshold", float(v)))
        f.addRow("Confidence", self.fd_conf)

        self.fd_iou = QDoubleSpinBox(); self.fd_iou.setRange(0.1, 0.95); self.fd_iou.setValue(s.iou_threshold)
        self.fd_iou.valueChanged.connect(lambda v: setattr(s, "iou_threshold", float(v)))
        f.addRow("IoU", self.fd_iou)

        self.fd_min = QSpinBox(); self.fd_min.setRange(8, 1024); self.fd_min.setValue(s.min_face_size)
        self.fd_min.valueChanged.connect(lambda v: setattr(s, "min_face_size", int(v)))
        f.addRow("Min yüz boyutu (px)", self.fd_min)

        info = QLabel("Model: <b>yolov8l-face.pt</b> "
                      "(WIDER Face AP@0.5 0.685, 11.7 ms median)")
        info.setWordWrap(True)
        f.addRow(info)
        parent_layout.addWidget(gb)

    def _on_face_detect_toggled(self, on: bool) -> None:
        self.settings.face_detect.enabled = bool(on)
        # face_match is meaningful only while face_detect is active
        if not on:
            self.settings.face_match.enabled = False
            self._fm_groupbox.setChecked(False)
            self._fm_groupbox.setEnabled(False)
        else:
            self._fm_groupbox.setEnabled(True)
        self._refresh_plan_preview()

    # ---- FACE VERIFICATION ---- #
    def _build_face_match_group(self, parent_layout) -> None:
        s = self.settings.face_match
        gb = QGroupBox("🔎  Yüz Eşleştirme (1:N gallery)")
        gb.setCheckable(True)
        gb.setChecked(s.enabled and self.settings.face_detect.enabled)
        gb.setEnabled(self.settings.face_detect.enabled)
        gb.toggled.connect(lambda b: (setattr(s, "enabled", bool(b)), self._refresh_plan_preview()))
        self._fm_groupbox = gb
        f = QFormLayout(gb)

        warn = QLabel("⚠  Bu modül için Yüz Tespiti aktif olmalı.")
        warn.setStyleSheet("color:#92400e;")
        warn.setWordWrap(True)
        f.addRow(warn)

        self.fm_thresh = QDoubleSpinBox(); self.fm_thresh.setRange(0.20, 0.95); self.fm_thresh.setSingleStep(0.05); self.fm_thresh.setValue(s.similarity_threshold)
        self.fm_thresh.valueChanged.connect(lambda v: setattr(s, "similarity_threshold", float(v)))
        f.addRow("Eşleşme eşiği (cosine)", self.fm_thresh)

        # Bulk file picker
        self.lst = QListWidget()
        self.lst.setMaximumHeight(120)
        for p in s.gallery_paths:
            self.lst.addItem(p)
        f.addRow("Galeri görselleri", self.lst)

        row = QHBoxLayout()
        b_add = QPushButton("Fotoğraf Ekle…")
        b_add.clicked.connect(self._add_gallery_files)
        b_clr = QPushButton("Temizle")
        b_clr.clicked.connect(self._clear_gallery_files)
        b_reload = QPushButton("Galeriyi Tara")
        b_reload.clicked.connect(self.reload_gallery_clicked.emit)
        row.addWidget(b_add)
        row.addWidget(b_clr)
        row.addWidget(b_reload)
        wrap = QWidget(); wrap.setLayout(row)
        f.addRow(wrap)

        info = QLabel("Model: <b>InsightFace ArcFace (buffalo_l)</b> "
                      "(LFW %99.57 acc, %0.70 EER)")
        info.setWordWrap(True)
        f.addRow(info)
        parent_layout.addWidget(gb)

    # --------------- handlers --------------- #
    def _add_gallery_files(self) -> None:
        files, _ = QFileDialog.getOpenFileNames(
            self, "Galeri için fotoğraf seç",
            str(Path.cwd()),
            "Images (*.jpg *.jpeg *.png *.bmp);;All (*)",
        )
        if not files:
            return
        existing = set(self.settings.face_match.gallery_paths)
        for f in files:
            if f in existing:
                continue
            self.settings.face_match.gallery_paths.append(f)
            self.lst.addItem(f)

    def _clear_gallery_files(self) -> None:
        self.settings.face_match.gallery_paths.clear()
        self.lst.clear()

    def _save_settings(self) -> None:
        from ..utils.paths import CONFIG_PATH
        self.settings.save(CONFIG_PATH)

    def _load_settings(self) -> None:
        from ..utils.paths import CONFIG_PATH
        new = Settings.load(CONFIG_PATH)
        # in-place update (keep the reference)
        for k in ("camera", "performance", "alerts", "anomaly", "weapon",
                  "abandoned", "face_detect", "face_match"):
            cur = getattr(self.settings, k)
            for f, v in vars(getattr(new, k)).items():
                setattr(cur, f, v)
        # rebuild form widgets — simple way: redraw the whole UI
        for i in reversed(range(self.layout().count())):
            item = self.layout().itemAt(i)
            w = item.widget()
            if w:
                w.setParent(None)
        self._build()

    # --------------- public --------------- #
    def set_running(self, running: bool) -> None:
        self.btn_start.setEnabled(not running)
        self.btn_stop.setEnabled(running)
