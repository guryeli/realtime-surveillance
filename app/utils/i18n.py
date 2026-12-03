"""Optional English user interface (v1.2.1).

The interface was written in Turkish. Start the application with
    python run.py --lang en        (or set the environment variable RS_LANG=en)
to show the interface, the on-frame labels and the alarm texts in English. The translation is applied at run
time (Qt widget texts, status/log messages and every text drawn on the video frame), so the processing code and
the saved settings are unchanged. Without the option the application behaves exactly as before.
"""
from __future__ import annotations

import os
import re
import sys

LANG = "en" if ("--lang" in sys.argv and sys.argv[sys.argv.index("--lang") + 1:][:1] == ["en"]) \
    else os.environ.get("RS_LANG", "tr").lower()
if "--lang" in sys.argv:                                 # do not pass the option on to Qt
    i = sys.argv.index("--lang"); del sys.argv[i:i + 2]

# ---- whole strings ----
EXACT = {
    # main window
    "Realtime Surveillance — Entegre Güvenlik İzleme": "Realtime Surveillance — Integrated Security Monitoring",
    "Hazır — sol panelden modülleri seçip Başlat'a basın. F11: tam ekran, ESC: çıkış":
        "Ready — select the modules in the left panel and press Start. F11: full screen, ESC: exit",
    "Modeller yükleniyor...": "Loading models...", "Modeller hazır.": "Models ready.",
    "Başlatılıyor...": "Starting...", "Durduruluyor...": "Stopping...", "Durduruldu": "Stopped", "Hata": "Error",
    "Modül seçilmedi": "No module selected",
    "En az bir modülü etkinleştirin (Anomali, Silah, Terk, Yüz, ...).":
        "Enable at least one module (Anomaly, Weapon, Abandoned, Face, ...).",
    "Akış başlatılınca galeri otomatik taranır.": "The gallery is scanned automatically when the stream starts.",
    "Debug video": "Debug video",
    "“Webcam yerine yerel video” açıkken bir video dosyası seçin veya kutuyu kapatın.":
        "Select a video file while “Local video instead of webcam” is on, or clear the box.",
    "Akış başladı.": "Stream started.", "Worker kapandı.": "Worker stopped.",
    "Debug video açılamadı (dosya yolu veya codec kontrol edin).": "Debug video could not be opened (check the file path or codec).",
    "Kamera / akış açılamadı.": "Camera / stream could not be opened.",
    "Debug video yeniden açılamadı.": "Debug video could not be reopened.",
    "Debug: video sonu — döngü ile başa sarıldı.": "Debug: end of video — rewound (loop).",
    "Debug: video bitti (döngü kapalı). Akış durdu.": "Debug: video ended (loop off). Stream stopped.",
    # video panel
    "Sistem hazır": "System ready", "Başlat'a bas": "Press Start",
    "İzleme aktif — tespit bekleniyor": "Monitoring active — waiting for detections",
    "FPS — | bekleniyor": "FPS — | waiting",
    # settings panel
    "λ — modül bazlı (Δt, k) (önerilen)": "λ — module-wise (Δt, k) (recommended)",
    "Tek değerli Δt (en büyük Δt)": "Single-valued Δt (largest Δt)",
    "Global — tüm modüller aynı karede": "Global — all modules on the same frame",
    "Realtime Surveillance — Ayarlar": "Realtime Surveillance — Settings",
    "▶  Başlat": "▶  Start", "■  Durdur": "■  Stop",
    "Ayarları Kaydet": "Save settings", "Ayarları Yükle": "Load settings",
    "📷 Kamera": "📷 Camera", "Webcam index": "Webcam index",
    "RTSP/HTTP URL (opsiyonel, doluysa öncelikli)": "RTSP/HTTP URL (optional, takes priority if set)",
    "Veya URL": "Or URL", "İşlenecek çözünürlük": "Processing resolution",
    "Native (resolution=native ise)": "Native (if resolution = native)", "FPS cap": "FPS cap",
    "<small>Debug’ta yerel video seçilirse webcam/URL yerine o dosya kaynak olur (öncelik sırası: debug video → URL → webcam).</small>":
        "<small>If a local video is selected under Debug, that file is used instead of the webcam/URL (priority: debug video → URL → webcam).</small>",
    "🐛  Debug — Video simülasyonu (webcam yerine)": "🐛  Debug — Video simulation (instead of webcam)",
    "Webcam / RTSP yerine yerel video dosyası kullan": "Use a local video file instead of webcam / RTSP",
    "/path/to/video.mp4  veya  …/AnomaliDedection/data/videos/…": "/path/to/video.mp4  or  …/data/videos/…",
    "Dosya seç…": "Choose file…", "Video dosyası": "Video file",
    "Videoyu döngüde oynat (bitince başa sar)": "Loop the video (rewind at the end)",
    "Videoyu gerçek zamanlı hızda oynat (yavaş / ağır işlemde ara kareleri at)":
        "Play the video in real time (drop intermediate frames when processing is slow)",
    "Açıkken kaynak videonun FPS’i ile senkronlanır; inference uzun sürerse decode edilmeden kare atlanır — ağır yavaş çekim etkisi oluşmaz. Kapalıyken dosya mümkün olduğunca hızlı okunur (üst sınır yok).":
        "When on, playback is synchronised with the FPS of the source video; if inference takes long, frames are skipped without decoding — no slow-motion effect. When off, the file is read as fast as possible (no upper limit).",
    "<small>OpenCV destekli formatlar: MP4, AVI, MOV … İşleme çözünürlüğü ve frame skip aynı webcam gibi uygulanır.</small>":
        "<small>Formats supported by OpenCV: MP4, AVI, MOV … Processing resolution and frame skip are applied as for a webcam.</small>",
    "Debug için video seç": "Choose a video for debugging",
    "Video (*.mp4 *.avi *.mov *.mkv *.webm);;Tüm dosyalar (*)": "Video (*.mp4 *.avi *.mov *.mkv *.webm);;All files (*)",
    "⚙️  Performans / Cihaz": "⚙️  Performance / Device", "Aktif cihaz": "Active device",
    "Yalnızca Global kipte: 0=her frame işle, 1=2 frame'de 1, 2=3 frame'de 1 ...":
        "Global mode only: 0 = process every frame, 1 = one in 2 frames, 2 = one in 3 frames ...",
    "Frame skip (global)": "Frame skip (global)", "Seed": "Seed",
    "🔔  Tespit Kaydı / Alarm": "🔔  Detection log / Alarm",
    "Tespit anının görselini kaydet (.jpg)": "Save the image of the detection (.jpg)",
    "Detayları JSON olarak kaydet (.json)": "Save the details as JSON (.json)",
    "Alarm sesi çal": "Play alarm sound", "Banner süresi (sn)": "Banner duration (s)",
    "⏱  Gerçek zamanlı zamanlama (λ = Δt, k)": "⏱  Real-time scheduling (λ = Δt, k)",
    "Zamanlama kipi": "Scheduling mode", "Kare bütçesi T = 1000 / hedef FPS (ms)": "Frame budget T = 1000 / target FPS (ms)",
    "Hedef FPS": "Target FPS", "Δt'yi çalışırken ölç ve λ'yı güncelle (adaptif)": "Measure Δt at run time and update λ (adaptive)",
    "<b>Modül</b>": "<b>Module</b>", "Anomali": "Anomaly", "Silah": "Weapon", "Terk": "Abandoned",
    "Yüz tespit": "Face detection", "Yüz eşleştirme": "Face verification", "<small>yüz tespitiyle</small>": "<small>with face detection</small>",
    "🚨  Anomali Tespiti (kalabalık paniği & yoğunluk)": "🚨  Anomaly detection (crowd panic & density)",
    "Üst yoğunluk (toplam kişi)": "Density limit (total people)", "Hücre başına üst sınır (hotspot)": "Limit per cell (hotspot)",
    "Koşma hızı eşiği (px/sn)": "Running speed threshold (px/s)", "Koşan oran (panik için)": "Running ratio (for panic)",
    "Min koşan kişi": "Min. running people", "Min toplam kişi (panik için)": "Min. total people (for panic)",
    "Alarm dayanıklılık (sn)": "Alarm persistence (s)", "Cooldown (sn)": "Cooldown (s)",
    "Inference çözünürlüğü. 960–1280 hızlı/uzak insanda recall artırır; GPU ve ms maliyeti yükselir.":
        "Inference resolution. 960–1280 increases recall for fast/distant people; GPU and ms cost increase.",
    "max_det (kalabalık)": "max_det (crowd)", "Hız penceresi (kare)": "Speed window (samples)",
    "yolov8m.pt veya yolov8l.pt …": "yolov8m.pt or yolov8l.pt …", "Ağırlık dosyası (models/anomaly/)": "Weight file (models/anomaly/)",
    "🔫  Silah Tespiti": "🔫  Weapon detection", "Confidence eşiği": "Confidence threshold",
    "Min ardışık analiz (FP↓)": "Min. consecutive analyses (FP↓)",
    "🎒  Terk Edilmiş Nesne": "🎒  Abandoned object", "Terk edilme süresi (sn)": "Abandonment time (s)",
    "Sahip mesafesi (% köşegen)": "Ownership distance (% of diagonal)", "Ayrılma mesafesi (% köşegen)": "Detach distance (% of diagonal)",
    "Kayıp iz tutma süresi (sn)": "Lost-track retention (s)",
    "Model: <b>yolov8m.pt</b> (COCO: person, backpack, handbag, suitcase) + kişi/çanta için ayrı ByteTrack; sahip kimliğine bağlı durum makinesi (v1.1)":
        "Model: <b>yolov8m.pt</b> (COCO: person, backpack, handbag, suitcase) + separate ByteTrack for persons/bags; state machine tied to the owner identity (v1.1)",
    "🙂  Yüz Tespiti": "🙂  Face detection", "Min yüz boyutu (px)": "Min. face size (px)",
    "🔎  Yüz Eşleştirme (1:N gallery)": "🔎  Face verification (1:N gallery)",
    "⚠  Bu modül için Yüz Tespiti aktif olmalı.": "⚠  Face detection must be enabled for this module.",
    "Eşleşme eşiği (cosine)": "Match threshold (cosine)", "Galeri görselleri": "Gallery images",
    "Fotoğraf Ekle…": "Add photos…", "Temizle": "Clear", "Galeriyi Tara": "Scan gallery",
    "Galeri için fotoğraf seç": "Choose photos for the gallery",
    "λ: modül yok": "λ: no module",
}
# Help texts that are long HTML paragraphs: translated by their beginning
PREFIX = {
    "<small>Her modül kendi periyodunda": "<small>Each module runs with its own period (once every k+1 frames) and is shifted to different frames; "
        "the k values are chosen automatically so that the mean load Σ Δt/(k+1) ≤ 1000/target FPS. K<sub>max</sub>: the largest "
        "frame skip that does not impair detection.</small>",
    "<small>Hızlı hareket:": "<small>Fast motion: first <b>imgsz↑</b> and <b>conf↓</b>; if needed copy <b>yolov8l.pt</b>. "
        "A very large frame skip lowers the recall of the anomaly module (K<sub>max</sub>).</small>",
}
# ---- fragments of composed (dynamic) texts; applied in this order ----
FRAG = [
    (r"Kolektif panik: (\d+)/(\d+) kişi koşuyor \(oran ([^)]*)\)", r"Collective panic: \1/\2 people running (ratio \3)"),
    (r"Yoğunluk anomalisi: ", "Density anomaly: "), (r"\btoplam (\d+) > ", r"total \1 > "),
    (r"Terk edilmiş çanta \(#(\d+)\) — (\d+)s", r"Abandoned bag (#\1) — \2 s"),
    (r"çanta#(\d+)", r"bag#\1"), (r"^yüz (?=[\d.]+$)", "face "),
    (r"Eşleşme: ", "Match: "), (r"Silah tespit edildi \(", "Weapon detected ("),
    (r"Yüz galerisi yeniden tarandı: (\d+) kişi", r"Face gallery rescanned: \1 people"),
    (r"^Cihaz: ", "Device: "), (r"^Debug: video kaynağı — ", "Debug: video source — "),
    (r"Debug: gerçek zaman senkron — kaynak ([\d.]+) FPS, hedef ([\d.]+) FPS \(işlem yetişmezse kare atlanır\)\.",
     r"Debug: real-time sync — source \1 FPS, target \2 FPS (frames are dropped if processing falls behind)."),
    (r"^Worker hatası: ", "Worker error: "), (r"^İşleme hatası: ", "Processing error: "),
    (r"^Debug video bulunamadı:", "Debug video not found:"), (r"^Dosya bulunamadı:", "File not found:"),
    (r"^\[HATA\] ", "[ERROR] "),
    (r"<small>Önizleme \(seçili modüller\): ", "<small>Preview (selected modules): "),
    (r"<small>Önizleme \(tüm modüller\): ", "<small>Preview (all modules): "), (r", tepe (\d+) ms", r", peak \1 ms"),
    (r"CPU mevcut \(evet\)", "CPU available (yes)"), (r"CPU mevcut \(hayır\)", "CPU available (no)"),
    (r"GPU mevcut: hayır", "GPU available: no"), (r"GPU mevcut: ", "GPU available: "),
    # module names shown in the overlay, banner and status line
    (r"\bYUZ_ESL\b", "FACE_VER"), (r"\bANOMALI\b", "ANOMALY"), (r"\bSILAH\b", "WEAPON"),
    (r"\bTERK\b", "ABANDONED"), (r"\bYUZ\b", "FACE"),
    # short task names in the plan summary (λ[...] AN k3 SI k6 TE k19 YU k5)
    (r"(?<=[\] ])SI k(?=\d)", "WE k"), (r"(?<=[\] ])TE k(?=\d)", "AB k"), (r"(?<=[\] ])YU k(?=\d)", "FA k"),
]
FRAG = [(re.compile(a), b) for a, b in FRAG]


def tr(text):
    """Translates a Turkish interface text to English when the English interface is selected."""
    if LANG != "en" or not isinstance(text, str) or not text:
        return text
    if text in EXACT:
        return EXACT[text]
    for p, v in PREFIX.items():
        if text.startswith(p):
            return v
    for rx, rep in FRAG:
        text = rx.sub(rep, text)
    return text


def install_qt() -> None:
    """Wraps the Qt widget classes used by the interface so that their texts pass through tr().
    Must be called before the app.ui modules are imported. Does nothing for the Turkish interface."""
    if LANG != "en":
        return
    from PySide6 import QtWidgets as W

    def first_str(args):
        args = list(args)
        if args and isinstance(args[0], str):
            args[0] = tr(args[0])
        return args

    class QLabel(W.QLabel):
        def __init__(self, *a, **k): super().__init__(*first_str(a), **k)
        def setText(self, t): super().setText(tr(t))
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QPushButton(W.QPushButton):
        def __init__(self, *a, **k): super().__init__(*first_str(a), **k)
        def setText(self, t): super().setText(tr(t))
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QCheckBox(W.QCheckBox):
        def __init__(self, *a, **k): super().__init__(*first_str(a), **k)
        def setText(self, t): super().setText(tr(t))
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QGroupBox(W.QGroupBox):
        def __init__(self, *a, **k): super().__init__(*first_str(a), **k)
        def setTitle(self, t): super().setTitle(tr(t))

    class QComboBox(W.QComboBox):
        def addItem(self, *a, **k):
            a = list(a)
            for i, x in enumerate(a[:2]):
                if isinstance(x, str):
                    a[i] = tr(x); break
            super().addItem(*a, **k)
        def addItems(self, items): super().addItems([tr(x) for x in items])
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QLineEdit(W.QLineEdit):
        def setPlaceholderText(self, t): super().setPlaceholderText(tr(t))
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QSpinBox(W.QSpinBox):
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QDoubleSpinBox(W.QDoubleSpinBox):
        def setToolTip(self, t): super().setToolTip(tr(t))

    class QFormLayout(W.QFormLayout):
        def addRow(self, *a):
            super().addRow(*first_str(a))

    class QStatusBar(W.QStatusBar):
        def showMessage(self, t, *a): super().showMessage(tr(t), *a)

    class QTextEdit(W.QTextEdit):
        def append(self, t): super().append(tr(t))

    class QMainWindow(W.QMainWindow):
        def setWindowTitle(self, t): super().setWindowTitle(tr(t))

    class QMessageBox(W.QMessageBox):
        @staticmethod
        def warning(parent, title, text, *a): return W.QMessageBox.warning(parent, tr(title), tr(text), *a)
        @staticmethod
        def critical(parent, title, text, *a): return W.QMessageBox.critical(parent, tr(title), tr(text), *a)
        @staticmethod
        def information(parent, title, text, *a): return W.QMessageBox.information(parent, tr(title), tr(text), *a)

    class QFileDialog(W.QFileDialog):
        @staticmethod
        def getOpenFileName(parent=None, caption="", directory="", filter="", *a):
            return W.QFileDialog.getOpenFileName(parent, tr(caption), directory, tr(filter), *a)
        @staticmethod
        def getOpenFileNames(parent=None, caption="", directory="", filter="", *a):
            return W.QFileDialog.getOpenFileNames(parent, tr(caption), directory, tr(filter), *a)

    for c in (QLabel, QPushButton, QCheckBox, QGroupBox, QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox,
              QFormLayout, QStatusBar, QTextEdit, QMainWindow, QMessageBox, QFileDialog):
        setattr(W, c.__name__, c)
