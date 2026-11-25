"""
MediaPipe Holistic nokta cikarma testi
======================================

Amac: Bir videodan (ya da web kamerasindan) el, vucut ve yuz noktalarini cikarip
ekranda cizmek. Bu, projenin ilk halkasi: butun egitim verisi bu noktalardan
uretilecek, o yuzden once noktalarin dogru ciktigini kendi gozumuzle gormeliyiz.

Kullanim
--------
  .venv\\Scripts\\python src\\test_mediapipe.py                      # web kamerasi
  .venv\\Scripts\\python src\\test_mediapipe.py --video yol\\a.mp4    # video dosyasi
  .venv\\Scripts\\python src\\test_mediapipe.py --video a.mp4 --penceresiz   # ekran yok, sadece ozet
  .venv\\Scripts\\python src\\test_mediapipe.py --karmasiklik 2       # daha isabetli, daha yavas
  .venv\\Scripts\\python src\\test_mediapipe.py --sessiz             # MediaPipe uyarilarini gizle

Neden mediapipe 0.10.21 ve neden eski "solutions" API'si?
---------------------------------------------------------
Bu iki karar deneyle verildi, tercih degil zorunluluk:

1. SURUM: mediapipe 0.10.30 ve sonrasi (1.2.3 dahil) imzasiz bir yerel kutuphane
   kullaniyor (libmediapipe.dll, 66 MB). Bu makinede Windows 11'in Akilli
   Uygulama Denetimi (Smart App Control) ozelligi acik ve o dosyayi yuklemeyi
   reddediyor: "OSError [WinError 4551] Uygulama Denetimi ilkesi bu dosyayi
   engelledi". 0.10.21 farkli bir ikili kullaniyor (_framework_bindings.pyd) ve
   engellenmiyor. Alternatif, Windows'un guvenlik ayarini kalici olarak
   kapatmakti - Windows 11'de geri acilamadigi icin tercih edilmedi.

2. API: 0.10.30 ve sonrasi eski `mp.solutions.holistic` arayuzunu tamamen
   kaldirdi. 0.10.21 hem eskisini hem yenisini (Tasks API) barindiran son surum.
   Eski API secildi cunku isaret dili literaturundeki ornek kodlarin neredeyse
   tamami onu kullaniyor (kaynak bulmak ve karsilastirmak kolay) ve cizim
   yardimcilari (drawing_utils) hazir geliyor.

Cikarilan nokta sayisi (her kare icin)
--------------------------------------
  vucut (pose)   :  33 nokta
  yuz (face)     : 468 nokta
  sol el         :  21 nokta
  sag el         :  21 nokta
Toplam 543 nokta x 3 koordinat (x, y, z) = kare basina 1629 sayi.

Isaret dili icin asil belirleyici olan EL noktalari; vucut noktalari isaretin
nerede yapildigini (gogus hizasi, bas hizasi) soyler. Yuzun 468 noktasinin
tamami gereksiz derecede ayrintili - modellemede buyuk olasilikla sadece birkac
yuz noktasi (agiz, kaslar) kullanilacak. Bu karar EDA asamasinda verilecek.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import sys
import time
from pathlib import Path

# Cikti baska bir yere yonlendirildiginde (dosyaya yazma, borulama) Python
# Windows'ta UTF-8 yerine yerel kod sayfasini kullanir ve Turkce harfler bozulur
# ("OZET" yerine "�ZET"). Konsola dogrudan yazarken sorun yok, bu yuzden ayari
# sadece gerektiginde degistiriyoruz.
if sys.stdout.encoding and sys.stdout.encoding.lower().replace("-", "") != "utf8":
    with contextlib.suppress(Exception):
        getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

import cv2
import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic
mp_cizim = mp.solutions.drawing_utils
mp_stil = mp.solutions.drawing_styles


@contextlib.contextmanager
def uyarilari_sustur(aktif: bool):
    """MediaPipe'in C++ katmanindan gelen uyari akisini (stderr) gecici olarak kapatir.

    MediaPipe her baslatmada onlarca satir uyari basar:
      "W0000 ... Feedback manager requires a model with a single signature..."
      "W0000 ... Using NORM_RECT without IMAGE_DIMENSIONS..."
    Bunlar zararsizdir (model yine dogru calisir) ama ciktiyi okunamaz hale getirir.

    DENENDI VE ISE YARAMADI: GLOG_minloglevel=2/3 cevre degiskeni,
    TF_CPP_MIN_LOG_LEVEL ve absl.logging.set_verbosity(ERROR). Ucu de bu
    satirlari kesmiyor, cunku mesajlar C++ tarafindan dogrudan isletim sistemi
    seviyesinde stderr'e yaziliyor; Python'un log ayarlari oraya ulasmiyor.
    Geriye tek guvenilir yol kaliyor: stderr dosya tanimlayicisini (fd 2)
    isletim sistemi seviyesinde bos cihaza yonlendirmek.

    DIKKAT: Bu, o sure boyunca GERCEK hata mesajlarini da gizler. Bu yuzden
    varsayilan olarak KAPALI; sadece --sessiz verildiginde devreye girer.
    """
    if not aktif:
        yield
        return

    sys.stderr.flush()
    stderr_kopyasi = os.dup(2)          # orijinal stderr'i sakla
    bos_cihaz = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(bos_cihaz, 2)           # fd 2 artik bos cihaza gidiyor
        yield
    finally:
        os.dup2(stderr_kopyasi, 2)      # her durumda geri al
        os.close(bos_cihaz)
        os.close(stderr_kopyasi)


# ---------------------------------------------------------------- CIZIM

def iskeleti_ciz(kare: np.ndarray, sonuc, yuz_ciz: bool = True) -> None:
    """Bulunan noktalari kare uzerine cizer.

    Eski API'nin hazir cizim stilleri kullaniliyor: el eklemleri parmak parmak
    renklendirilir, vucut iskeleti kalin cizgilerle gosterilir. Yuz agi (468
    nokta) cok yogun oldugu icin sadece ana hatlari (contours) ciziliyor,
    yoksa goruntu okunamaz hale geliyor.
    """
    if yuz_ciz and sonuc.face_landmarks:
        mp_cizim.draw_landmarks(
            kare, sonuc.face_landmarks, mp_holistic.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,   # 468 nokta tek tek cizilmesin, sadece hatlar
            connection_drawing_spec=mp_stil.get_default_face_mesh_contours_style())

    if sonuc.pose_landmarks:
        mp_cizim.draw_landmarks(
            kare, sonuc.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_stil.get_default_pose_landmarks_style())

    for el in (sonuc.left_hand_landmarks, sonuc.right_hand_landmarks):
        if el:
            mp_cizim.draw_landmarks(
                kare, el, mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=mp_stil.get_default_hand_landmarks_style(),
                connection_drawing_spec=mp_stil.get_default_hand_connections_style())


def bilgi_yaz(kare: np.ndarray, satirlar: list[str]) -> None:
    """Sol uste bilgi satirlari yazar.

    Not: OpenCV'nin putText fonksiyonu Turkce karakter cizemez (s, g, i yerine
    soru isareti koyar). Bu yuzden EKRAN yazilari ASCII; kod aciklamalari ve
    terminal ciktisi Turkce.
    """
    for i, metin in enumerate(satirlar):
        y = 28 + i * 26
        # Once kalin siyah, ustune beyaz: her zeminde okunur olsun
        cv2.putText(kare, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kare, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------- ANA AKIS

def calistir(kaynak, *, karmasiklik: int, ayna: bool, pencere: bool,
             yuz_ciz: bool, maks_kare: int | None, sessiz: bool = False) -> dict:
    """Kaynagi kare kare okur, noktalari cikarir, cizer ve istatistik toplar."""

    yakala = cv2.VideoCapture(kaynak)
    if not yakala.isOpened():
        sys.exit(f"[hata] Kaynak acilamadi: {kaynak}\n"
                 "       Video icin dosya yolunu, kamera icin dogru indeksi kontrol et.")

    video_mu = isinstance(kaynak, str)
    fps_video = yakala.get(cv2.CAP_PROP_FPS) or 30.0
    toplam_kare = int(yakala.get(cv2.CAP_PROP_FRAME_COUNT)) if video_mu else 0

    print(f"[kaynak] {'Video: ' + str(kaynak) if video_mu else f'Web kamerasi #{kaynak}'}")
    if video_mu:
        print(f"[kaynak] {toplam_kare} kare, {fps_video:.1f} FPS")
    print(f"[model]  model_complexity={karmasiklik}  "
          f"(0=hizli/kaba, 1=dengeli, 2=yavas/isabetli)")
    if pencere:
        print("[bilgi]  Pencereyi kapatmak icin 'q' tusuna bas.")

    sayac = {"kare": 0, "vucut": 0, "sol_el": 0, "sag_el": 0, "iki_el": 0, "yuz": 0}
    nokta_sayilari: dict[str, int] = {}
    baslangic = time.perf_counter()

    # static_image_mode=False: video modu. MediaPipe onceki karede buldugu yeri
    # hatirlayip takip eder, her karede sifirdan arama yapmaz. Hem daha hizli
    # hem de noktalar kareler arasinda daha az titrer. Tek fotograf islerken
    # True verilmeli, yoksa takip mantigi yanlis sonuc uretir.
    with uyarilari_sustur(sessiz), \
         mp_holistic.Holistic(static_image_mode=False,
                              model_complexity=karmasiklik,
                              smooth_landmarks=True,
                              refine_face_landmarks=False,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            okundu, kare = yakala.read()
            if not okundu:
                break
            if maks_kare and sayac["kare"] >= maks_kare:
                break

            # Aynalama: kamerada dogal hissettirir (kendini aynada gorur gibi).
            # DIKKAT: ayna sol ve sag eli yer degistirir. Egitim verisinde bu
            # yuzden aynalama ancak bilincli bir veri artirma adimi olarak,
            # etiketler de buna gore ayarlanarak kullanilabilir.
            if ayna:
                kare = cv2.flip(kare, 1)

            # MediaPipe RGB bekler, OpenCV BGR verir.
            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            # writeable=False: MediaPipe'in diziyi kopyalamadan okumasini saglar,
            # kucuk ama bedava bir hiz kazanci.
            rgb.flags.writeable = False
            sonuc = holistic.process(rgb)

            sayac["kare"] += 1
            sol, sag = sonuc.left_hand_landmarks, sonuc.right_hand_landmarks
            if sonuc.pose_landmarks:
                sayac["vucut"] += 1
            if sonuc.face_landmarks:
                sayac["yuz"] += 1
            if sol:
                sayac["sol_el"] += 1
            if sag:
                sayac["sag_el"] += 1
            if sol and sag:
                sayac["iki_el"] += 1

            # Nokta sayilarini bir kez kaydet: 33 / 468 / 21 / 21 beklenir.
            if not nokta_sayilari:
                for ad, nk in (("vucut", sonuc.pose_landmarks),
                               ("yuz", sonuc.face_landmarks),
                               ("sol_el", sol), ("sag_el", sag)):
                    if nk:
                        nokta_sayilari[ad] = len(nk.landmark)

            if pencere:
                iskeleti_ciz(kare, sonuc, yuz_ciz=yuz_ciz)
                gecen = time.perf_counter() - baslangic
                bilgi_yaz(kare, [
                    f"kare {sayac['kare']}" + (f"/{toplam_kare}" if toplam_kare else ""),
                    f"FPS {sayac['kare'] / gecen:.1f}",
                    f"govde {'VAR' if sonuc.pose_landmarks else 'yok'}   "
                    f"sol el {'VAR' if sol else 'yok'}   sag el {'VAR' if sag else 'yok'}",
                    "cikis: q",
                ])
                cv2.imshow("MediaPipe Holistic testi", kare)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[bilgi] Kullanici 'q' ile cikti.")
                    break

    yakala.release()
    cv2.destroyAllWindows()
    sayac["sure"] = time.perf_counter() - baslangic
    sayac["nokta_sayilari"] = nokta_sayilari
    return sayac


def ozet_yazdir(s: dict) -> None:
    n = s["kare"]
    if n == 0:
        print("\n[uyarı] Hiç kare okunamadı. Kaynak boş ya da bozuk olabilir.")
        return

    print("\n" + "=" * 54)
    print("ÖZET")
    print("=" * 54)
    print(f"İşlenen kare        : {n}")
    print(f"Süre                : {s['sure']:.1f} saniye  "
          f"({n / s['sure']:.1f} kare/saniye)")
    print("-" * 54)
    print("Noktanın bulunduğu kare oranları:")
    for ad, etiket in (("vucut", "Gövde"), ("yuz", "Yüz"),
                       ("sol_el", "Sol el"), ("sag_el", "Sağ el"),
                       ("iki_el", "İki el birlikte")):
        print(f"  {etiket:16s}: {s[ad]:>6} / {n}  ({s[ad] / n * 100:5.1f}%)")

    if s["nokta_sayilari"]:
        print("-" * 54)
        print("Parça başına nokta sayısı (ilk tespit edilen karede):")
        for ad, adet in s["nokta_sayilari"].items():
            print(f"  {ad:16s}: {adet:>4} nokta")
        toplam = sum(s["nokta_sayilari"].values())
        print(f"  {'TOPLAM':16s}: {toplam:>4} nokta  ->  "
              f"kare başına {toplam * 3} sayı (x, y, z)")

    print("-" * 54)
    # Bu oran projenin en kritik sayısı: eller bulunamazsa model öğrenecek
    # bir şey bulamaz. AUTSL videolarını işlerken her video için kaydedilmeli.
    el_orani = max(s["sol_el"], s["sag_el"]) / n * 100
    if el_orani < 50:
        print("[dikkat] El tespit oranı düşük (%.1f). Olası sebepler: ışık az," % el_orani)
        print("         el kadrajdan çıkıyor, hızlı hareket bulanıklığı (motion blur)")
        print("         ya da çözünürlük yetersiz. Veri hazırlama aşamasında bu oran")
        print("         her video için kaydedilip düşük olanlar ayıklanmalı.")
    else:
        print("[iyi] El tespit oranı yeterli; nokta çıkarma boru hattı çalışıyor.")


def main() -> None:
    cozumleyici = argparse.ArgumentParser(
        description="MediaPipe Holistic ile el/vücut/yüz noktası çıkarma testi")
    cozumleyici.add_argument("--video", type=str, default=None,
                             help="Video dosyası yolu (verilmezse web kamerası kullanılır)")
    cozumleyici.add_argument("--kamera", type=int, default=0,
                             help="Kamera indeksi (varsayılan 0)")
    cozumleyici.add_argument("--karmasiklik", type=int, default=1, choices=[0, 1, 2],
                             help="Model karmaşıklığı: 0 hızlı, 1 dengeli (varsayılan), 2 isabetli")
    cozumleyici.add_argument("--penceresiz", action="store_true",
                             help="Görüntü penceresi açma, sadece sayısal özet ver")
    cozumleyici.add_argument("--yuz-yok", dest="yuz_ciz", action="store_false",
                             help="Yüz ağını çizme (görüntü daha sade olur)")
    cozumleyici.add_argument("--maks-kare", type=int, default=None,
                             help="En fazla kaç kare işlensin (hızlı test için)")
    cozumleyici.add_argument("--sessiz", action="store_true",
                             help="MediaPipe'ın C++ uyarılarını gizle "
                                  "(gerçek hataları da gizler, dikkatli kullan)")
    cozumleyici.add_argument("--ayna", dest="ayna", action="store_true", default=None,
                             help="Görüntüyü aynala (kamerada varsayılan açık)")
    cozumleyici.add_argument("--ayna-yok", dest="ayna", action="store_false",
                             help="Aynalamayı kapat")
    arg = cozumleyici.parse_args()

    if arg.video:
        kaynak = arg.video
        if not Path(kaynak).exists():
            sys.exit(f"[hata] Video bulunamadı: {kaynak}")
        ayna = False if arg.ayna is None else arg.ayna   # videoda aynalama anlamsız
    else:
        kaynak = arg.kamera
        ayna = True if arg.ayna is None else arg.ayna    # kamerada doğal görünüm

    sayac = calistir(kaynak,
                     karmasiklik=arg.karmasiklik,
                     ayna=ayna,
                     pencere=not arg.penceresiz,
                     yuz_ciz=arg.yuz_ciz,
                     maks_kare=arg.maks_kare,
                     sessiz=arg.sessiz)
    ozet_yazdir(sayac)


if __name__ == "__main__":
    main()
