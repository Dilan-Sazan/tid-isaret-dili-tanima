"""
Rapor şekilleri
===============

Bilişim Tasarım Raporu'ndaki şekilleri ölçülmüş sonuç dosyalarından üretir.
Çıktı: reports/sekiller/*.png (300 dpi, baskıya uygun).

  .venv\\Scripts\\python src\\sekiller.py

Her şekil bir ölçüm dosyasından okunuyor (elle sayı yazılmıyor), böylece
sonuçlar değişirse şekiller yeniden üretilebilir.
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                  # noqa: E402
import numpy as np                                               # noqa: E402

getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

KOK = Path(__file__).resolve().parent.parent
RAPOR = KOK / "reports"
CIKTI = RAPOR / "sekiller"

# Doğrulanmış kategorik palet (dataviz referansı, ilk 3 yuva; CVD ΔE ≥ 9)
MAVI, TURUNCU, YESIL = "#2a78d6", "#eb6834", "#1baf7a"
METIN, IKINCIL, IZGARA = "#1f1f1e", "#5f5e58", "#e6e5e0"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.edgecolor": IKINCIL, "axes.labelcolor": METIN,
    "xtick.color": IKINCIL, "ytick.color": IKINCIL,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def yuzde(v: float) -> str:
    """Türkçe ondalık: %92,2"""
    return f"%{v:.1f}".replace(".", ",")


def gecmis_oku(etiket: str) -> tuple[np.ndarray, np.ndarray]:
    with open(RAPOR / f"{etiket}_gecmis.csv", encoding="utf-8") as f:
        s = list(csv.DictReader(f))
    return (np.array([int(r["devir"]) for r in s]),
            np.array([float(r["dogrulama_dogruluk"]) * 100 for r in s]))


def ozet_oku(etiket: str) -> dict:
    return json.loads((RAPOR / f"{etiket}_test_ozet.json").read_text(encoding="utf-8"))


def ogrenme_egrileri() -> None:
    """50 kelimede üç modelin doğrulama doğruluğu, devire göre."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for ad, etiket, renk in (("Transformer", "transformer_50sinif", MAVI),
                             ("GRU", "gru_50sinif", TURUNCU),
                             ("LSTM", "lstm_50sinif", YESIL)):
        x, y = gecmis_oku(etiket)
        i = int(np.argmax(y))
        ax.plot(x, y, color=renk, linewidth=2,
                label=f"{ad} (en iyi {yuzde(y[i])}, devir {x[i]})")
        ax.plot(x[i], y[i], "o", color=renk, markersize=6,
                markeredgecolor="white", markeredgewidth=1.5)
    ax.set_xlabel("Devir")
    ax.set_ylabel("Doğrulama doğruluğu (%)")
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right", frameon=False)
    ax.margins(x=0.02)
    fig.savefig(CIKTI / "ogrenme_egrileri_50.png")
    plt.close(fig)


def model_karsilastirma() -> None:
    """Kişi bağımsız test doğruluğu (tek seri: tek renk, değer etiketli)."""
    satir = [("Transformer\n50 kelime", "transformer_50sinif"),
             ("LSTM\n50 kelime", "lstm_50sinif"),
             ("Transformer\n226 kelime", "transformer_226sinif"),
             ("LSTM\n226 kelime", "lstm_226sinif"),
             ("Transformer\nhastane (42)", "transformer_42sinif_hastane")]
    adlar = [a for a, _ in satir]
    deger = [ozet_oku(e)["dogruluk"] * 100 for _, e in satir]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    cubuk = ax.bar(adlar, deger, color=MAVI, width=0.55)
    for c, v in zip(cubuk, deger):
        ax.text(c.get_x() + c.get_width() / 2, v + 1.5, yuzde(v),
                ha="center", va="bottom", color=METIN, fontsize=9)
    ax.set_ylabel("Test doğruluğu (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    fig.savefig(CIKTI / "model_karsilastirma_test.png")
    plt.close(fig)


def kisi_dogrulugu() -> None:
    """Hastane modelinde test kişisi başına doğruluk."""
    d = ozet_oku("transformer_42sinif_hastane")["kisi_dogruluk"]
    kisiler = sorted(d, key=lambda k: int(k.replace("signer", "")))
    deger = [d[k] * 100 for k in kisiler]
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    cubuk = ax.bar(kisiler, deger, color=MAVI, width=0.55)
    for c, v in zip(cubuk, deger):
        ax.text(c.get_x() + c.get_width() / 2, v + 1.2, yuzde(v),
                ha="center", va="bottom", color=METIN, fontsize=9)
    ax.set_ylabel("Doğruluk (%)")
    ax.set_ylim(0, 105)
    ax.grid(axis="x", visible=False)
    fig.savefig(CIKTI / "kisi_dogrulugu_hastane.png")
    plt.close(fig)


def boru_hatti() -> None:
    """Sistem akış şeması (eğitim ve canlı kullanım aynı ön işlemeyi paylaşıyor)."""
    satirlar = [["Video / kamera\nkaresi", "MediaPipe\nHolistic",
                 "115 nokta × 3\n(eksik = NaN)",
                 "Normalizasyon\n(omuz merkezi ve\nomuz genişliği)"],
                ["NaN doldurma +\nvarlık bayrakları",
                 "64 kareye\nyeniden örnekleme\n(325 öznitelik)",
                 "Transformer /\nLSTM / GRU", "Kelime\n(+ ilk 3 aday)"]]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.set_axis_off()
    ax.set_xlim(0, 4); ax.set_ylim(0, 2.25)
    gen, yuk = 0.78, 0.62
    konum = {}
    for r, satir in enumerate(satirlar):
        y = 1.45 - r * 1.05
        for i, metin in enumerate(satir):
            x = 0.11 + i
            renk = "#cde2fb" if metin.startswith(("MediaPipe", "Transformer")) else "#f2f1ec"
            ax.add_patch(plt.Rectangle((x, y), gen, yuk, facecolor=renk,
                                       edgecolor=IKINCIL, linewidth=0.8))
            ax.text(x + gen / 2, y + yuk / 2, metin, ha="center", va="center",
                    fontsize=8, color=METIN)
            konum[(r, i)] = (x, y)
    ok = dict(arrowstyle="->", color=IKINCIL, lw=1)
    for r in range(2):
        for i in range(3):
            x, y = konum[(r, i)]
            ax.annotate("", xy=(x + 1, y + yuk / 2), xytext=(x + gen, y + yuk / 2), arrowprops=ok)
    x1, y1 = konum[(0, 3)]; x2, y2 = konum[(1, 0)]
    # Satırlar arası bağlantı: aşağı -> sola (boşluktan) -> aşağı
    orta_y = (y1 + y2 + yuk) / 2
    ax.plot([x1 + gen / 2, x1 + gen / 2, x2 + gen / 2], [y1, orta_y, orta_y],
            color=IKINCIL, lw=1)
    ax.annotate("", xy=(x2 + gen / 2, y2 + yuk), xytext=(x2 + gen / 2, orta_y),
                arrowprops=ok)
    ax.text(2.0, 0.12, "Eğitimde ve canlı uygulamada aynı ön işleme fonksiyonları "
            "kullanılıyor (tutarlılık testi: fark 0)", ha="center", fontsize=8, color=IKINCIL)
    fig.savefig(CIKTI / "boru_hatti.png")
    plt.close(fig)


def ornek_iskelet(ad: str = "signer0_sample1") -> None:
    """Bir AUTSL karesine MediaPipe iskeletini çizer (ortadaki kare)."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    import cv2
    import mediapipe as mp
    yol = KOK / "data" / "raw" / "train" / f"{ad}_color.mp4"
    yakala = cv2.VideoCapture(str(yol))
    kareler = []
    while True:
        ok, k = yakala.read()
        if not ok:
            break
        kareler.append(k)
    yakala.release()
    if not kareler:
        print(f"[atla] video okunamadı: {yol}")
        return
    h = mp.solutions.holistic
    cizim, stil = mp.solutions.drawing_utils, mp.solutions.drawing_styles
    with h.Holistic(static_image_mode=False, model_complexity=1) as holistic:
        for k in kareler[: len(kareler) // 2 + 1]:       # takibi oturt, ortadaki kareye kadar
            sonuc = holistic.process(cv2.cvtColor(k, cv2.COLOR_BGR2RGB))
    kare = kareler[len(kareler) // 2].copy()
    ham = kare.copy()
    if sonuc.pose_landmarks:
        cizim.draw_landmarks(kare, sonuc.pose_landmarks, h.POSE_CONNECTIONS,
                             landmark_drawing_spec=stil.get_default_pose_landmarks_style())
    for el in (sonuc.left_hand_landmarks, sonuc.right_hand_landmarks):
        if el:
            cizim.draw_landmarks(kare, el, h.HAND_CONNECTIONS,
                                 landmark_drawing_spec=stil.get_default_hand_landmarks_style(),
                                 connection_drawing_spec=stil.get_default_hand_connections_style())
    birlesik = np.concatenate([ham, np.full((ham.shape[0], 12, 3), 255, np.uint8), kare], axis=1)
    cv2.imwrite(str(CIKTI / "ornek_iskelet.png"), birlesik)


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    for f in (ogrenme_egrileri, model_karsilastirma, kisi_dogrulugu, boru_hatti, ornek_iskelet):
        f()
        print(f"[tamam] {f.__name__}")
    print(f"Şekiller: {CIKTI}")


if __name__ == "__main__":
    main()
