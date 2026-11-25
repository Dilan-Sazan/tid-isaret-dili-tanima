"""
AUTSL videolarından MediaPipe noktalarını çıkarır
=================================================

Her videoyu kare kare işler, el/vücut/dudak noktalarını çıkarır ve video başına
bir `.npy` dosyası olarak kaydeder. Model bundan sonra videoları hiç görmez,
sadece bu sayı dizilerini okur.

Kullanım
--------
  # Önce küçük bir örnekle dene (5 video, tek işçi, ayrıntılı çıktı)
  .venv\\Scripts\\python src\\nokta_cikar.py --bolum val --sinir 5 --isci 1

  # Bir bölümün tamamı
  .venv\\Scripts\\python src\\nokta_cikar.py --bolum val
  .venv\\Scripts\\python src\\nokta_cikar.py --bolum train --isci 8

  # Hepsi
  .venv\\Scripts\\python src\\nokta_cikar.py --bolum hepsi

  # Normalizasyon fonksiyonunun doğruluğunu sına (veri gerekmez)
  .venv\\Scripts\\python src\\nokta_cikar.py --kendini-test

Çıktı biçimi
------------
`data/processed/{bolum}/signerX_sampleY.npy`
  - Tip   : float32
  - Şekil : (kare_sayisi, nokta_sayisi, 3)   -> son boyut (x, y, z)
  - EKSİK NOKTA = **NaN**, sıfır değil.

NaN tercihi bilinçli: el bulunamadığında sıfır yazmak, "elin tam kadrajın sol üst
köşesinde" demekle aynı sayıyı üretir ve model bunu gerçek bir konum sanır. NaN
belirsizlik bırakmaz; eğitimde `np.isnan` ile maske üretip istediğimiz gibi
doldururuz (sıfır, son görülen konum, ara değer...). Kararı sonraya bırakmak
36.302 videoyu yeniden işlemekten iyidir.

Hangi noktalar kaydediliyor?
----------------------------
MediaPipe Holistic kare başına 543 nokta verir: 33 vücut + 468 yüz + 21 + 21 el.
468 yüz noktasının tamamı işaret dili için gereksiz derecede ayrıntılı (yüz
ağının her üçgeni) ve dosya boyutunu 5 katına çıkarıyor. Seçimler:

  --nokta yok   : 33 vücut + 42 el                    =  75 nokta
  --nokta agiz  : 33 vücut + 42 el + 40 dudak         = 115 nokta  (VARSAYILAN)
  --nokta tam   : hepsi                               = 543 nokta

Varsayılan `agiz`, çünkü işaret dillerinde **ağız hareketi anlam taşır** (aynı el
hareketi farklı ağız biçimiyle farklı kelime olabilir) ama gözün her kirpiğini
saklamanın karşılığı yok. Dudak noktaları sihirli sayı olarak yazılmadı,
MediaPipe'ın kendi `FACEMESH_LIPS` tanımından türetiliyor.

Önemli: Holistic yüz modelini her hâlükârda çalıştırıyor (kapatma seçeneği yok),
yani dudak noktalarını saklamak bize ek HESAP maliyeti getirmiyor; sadece ek
disk. Bu yüzden saklamak mantıklı.

Vücut noktalarının 25-32 aralığı kalça/bacak. AUTSL videoları üst gövde çerçeveli
olduğu için bunlar genelde kadraj dışında ve MediaPipe onları tahminle uyduruyor.
Silmedim (eğitimde sütun seçerek atmak serbest) ama güvenilmemeli.

Değişmez kural: vücudun 33 noktası her seçimde dizinin BAŞINDA ve tam durur.
Bu yüzden omuzlar her zaman 11 ve 12 indeksindedir; normalizasyon buna dayanıyor.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

# Konsolsuz calistirmada (pythonw, zamanlanmis gorev) sys.stdout None olabilir;
# korumasiz reconfigure cagrisi orada AttributeError atar ve isci surecler coker.
if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

PROJE_KOK = Path(__file__).resolve().parent.parent
HAM = PROJE_KOK / "data" / "raw"
ISLENMIS = PROJE_KOK / "data" / "processed"

VUCUT_SAYISI = 33
YUZ_SAYISI = 468
EL_SAYISI = 21
SOL_OMUZ, SAG_OMUZ = 11, 12          # MediaPipe pose: LEFT_SHOULDER, RIGHT_SHOULDER

# Kalite raporu sütunları. Sabit tutuluyor çünkü rapor artık satır satır
# yazılıyor; ilk satırın anahtarlarından türetilemez (kesintide dosya zaten
# açılmış olabilir ve sütun sırası değişmemeli).
RAPOR_ALANLARI = ["ad", "durum", "kare", "nokta", "vucut_oran", "sol_el_oran",
                  "sag_el_oran", "yuz_oran", "en_az_bir_el_oran", "sure_sn",
                  "omuz_genisligi"]


# --------------------------------------------------------------- nokta seçimi

def dudak_indeksleri() -> list[int]:
    """Dudak noktalarını MediaPipe'ın kendi tanımından türetir (40 nokta)."""
    import mediapipe as mp
    baglantilar = mp.solutions.face_mesh_connections.FACEMESH_LIPS
    return sorted({i for bag in baglantilar for i in bag})


def yuz_indeksleri(secim: str) -> list[int]:
    if secim == "tam":
        return list(range(YUZ_SAYISI))
    if secim == "agiz":
        return dudak_indeksleri()
    return []                                       # "yok"


def nokta_sayisi(secim: str) -> int:
    return VUCUT_SAYISI + 2 * EL_SAYISI + len(yuz_indeksleri(secim))


# --------------------------------------------------------------- normalizasyon

def normalize_et(dizi: np.ndarray, kare_bazli: bool = False
                 ) -> tuple[np.ndarray, dict]:
    """Koordinatları vücut merkezine taşır ve omuz genişliğine böler.

    Neden gerekli: MediaPipe koordinatları kadraja göre 0-1 arasında verir. Kişi
    kameraya yakın durursa bütün sayılar büyür, uzaklaşırsa küçülür; sağa kayarsa
    x'ler artar. Model bu farkları işaretin parçası sanır ve başka bir kişiyi
    tanıyamaz. Kişi bağımsız test setinde başarı almanın ön koşulu bu adımdır.

    Nasıl: her noktadan iki omzun orta noktası çıkarılır (konum bağımsızlığı),
    sonra omuzlar arası mesafeye bölünür (ölçek bağımsızlığı).

    kare_bazli=False (VARSAYILAN): merkez ve ölçek, videonun tamamından ORTANCA
      ile hesaplanır. AUTSL'de kamera sabit ve kişi yerinde duruyor; tek bir
      ortanca değer hem yeterli hem gürültüye dayanıklıdır. Ayrıca gövdenin
      kendi hareketi (öne eğilme, omuz kaldırma) korunur - bu hareket işaretin
      parçası olabilir.
    kare_bazli=True: her kare kendi merkez/ölçeğiyle normalize edilir. Gövde
      hareketini tamamen siler ve omuz tespitindeki küçük titremeleri bütün
      noktalara yayar. Karşılaştırma deneyi için bırakıldı.

    z ekseni hakkında dürüst uyarı: MediaPipe'ın z değeri x,y ile aynı ölçekte
    değil (kabaca kadraj genişliğine göre, referansı da kalça merkezi). Aynı
    ölçeğe bölüyoruz ki büyüklük mertebesi benzer olsun, ama z'yi gerçek bir
    derinlik ölçüsü gibi yorumlamak yanlış olur.

    Dönüş: (normalize_dizi, bilgi_sozlugu)
    """
    if dizi.size == 0:
        return dizi, {"durum": "bos"}

    sol = dizi[:, SOL_OMUZ, :2]                  # (T, 2)
    sag = dizi[:, SAG_OMUZ, :2]
    gecerli = ~(np.isnan(sol).any(axis=1) | np.isnan(sag).any(axis=1))

    if not gecerli.any():
        # Hiçbir karede omuz bulunamadı: normalize edilemez.
        return dizi.copy(), {"durum": "omuz_yok", "gecerli_kare": 0}

    merkez_hepsi = (sol + sag) / 2.0                              # (T, 2)
    genislik_hepsi = np.linalg.norm(sol - sag, axis=1)            # (T,)

    if kare_bazli:
        merkez = merkez_hepsi.copy()
        olcek = genislik_hepsi.copy()
        # Omuzu bulunamayan karelerde ortanca değere düş
        merkez[~gecerli] = np.nanmedian(merkez_hepsi[gecerli], axis=0)
        olcek[~gecerli] = np.nanmedian(genislik_hepsi[gecerli])
        merkez = merkez[:, None, :]                               # (T, 1, 2)
        olcek = olcek[:, None, None]                              # (T, 1, 1)
    else:
        merkez = np.nanmedian(merkez_hepsi[gecerli], axis=0)[None, None, :]
        olcek = float(np.nanmedian(genislik_hepsi[gecerli]))
        olcek = np.array(olcek).reshape(1, 1, 1)

    # Omuz genişliği sıfıra yakınsa bölme patlar (kişi tam yandan duruyorsa olur)
    olcek = np.where(olcek < 1e-6, np.nan, olcek)

    cikti = dizi.copy()
    cikti[:, :, :2] = (cikti[:, :, :2] - merkez) / olcek
    cikti[:, :, 2:3] = cikti[:, :, 2:3] / olcek

    return cikti, {
        "durum": "tamam",
        "gecerli_kare": int(gecerli.sum()),
        "omuz_genisligi_ortanca": float(np.nanmedian(genislik_hepsi[gecerli])),
    }


# --------------------------------------------------------------- işçi süreç

_HOLISTIC = None        # her işçi sürecin kendi MediaPipe örneği
_YUZ_IND = None
_SECIM = None


def _isci_baslat(karmasiklik: int, secim: str) -> None:
    """Her işçi süreçte BİR kez çalışır: MediaPipe örneğini kurar.

    Örneği videolar arası yeniden kullanıyoruz (kurulum maliyeti ~1 saniye,
    36 bin videoda saatler eder) ama her videodan önce `reset()` çağırıyoruz ki
    bir videonun son karesindeki takip durumu sonraki videoya sızmasın.
    """
    global _HOLISTIC, _YUZ_IND, _SECIM
    os.environ.setdefault("GLOG_minloglevel", "2")
    import mediapipe as mp
    _SECIM = secim
    _YUZ_IND = yuz_indeksleri(secim)
    _HOLISTIC = mp.solutions.holistic.Holistic(
        static_image_mode=False,          # video modu: kareler arası takip
        model_complexity=karmasiklik,
        smooth_landmarks=True,
        refine_face_landmarks=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def _kareyi_cevir(sonuc, yuz_ind: list[int]) -> np.ndarray:
    """Tek karenin MediaPipe sonucunu (P, 3) diziye çevirir; eksikler NaN."""
    parcalar = []

    def al(nokta_listesi, beklenen: int, indeksler: list[int] | None = None):
        if nokta_listesi is None:
            adet = len(indeksler) if indeksler is not None else beklenen
            return np.full((adet, 3), np.nan, dtype=np.float32)
        ham = np.array([[n.x, n.y, n.z] for n in nokta_listesi.landmark],
                       dtype=np.float32)
        return ham[indeksler] if indeksler is not None else ham

    parcalar.append(al(sonuc.pose_landmarks, VUCUT_SAYISI))
    parcalar.append(al(sonuc.left_hand_landmarks, EL_SAYISI))
    parcalar.append(al(sonuc.right_hand_landmarks, EL_SAYISI))
    if yuz_ind:
        parcalar.append(al(sonuc.face_landmarks, YUZ_SAYISI, yuz_ind))

    return np.concatenate(parcalar, axis=0)


def video_isle(gorev: tuple[str, str, bool, int]) -> dict:
    """Tek videoyu işler ve .npy olarak kaydeder. İşçi süreçte çalışır."""
    video_yol, cikti_yol, normalize, kare_atla = gorev
    import cv2

    t0 = time.perf_counter()
    ad = Path(video_yol).stem.replace("_color", "")

    yakala = cv2.VideoCapture(video_yol)
    if not yakala.isOpened():
        return {"ad": ad, "durum": "acilamadi", "kare": 0}

    _HOLISTIC.reset()                     # önceki videodan kalan takip durumunu temizle
    kareler = []
    sayac = {"vucut": 0, "sol_el": 0, "sag_el": 0, "yuz": 0}
    okunan = -1

    while True:
        okundu, kare = yakala.read()
        if not okundu:
            break
        okunan += 1
        # Kare atlama: videoyu düşük FPS'te örnekler. Kare OKUMAK ucuz,
        # pahalı olan MediaPipe'a vermek; bu yüzden okuyup atlıyoruz.
        if kare_atla > 1 and okunan % kare_atla:
            continue
        rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        sonuc = _HOLISTIC.process(rgb)

        if sonuc.pose_landmarks:
            sayac["vucut"] += 1
        if sonuc.left_hand_landmarks:
            sayac["sol_el"] += 1
        if sonuc.right_hand_landmarks:
            sayac["sag_el"] += 1
        if sonuc.face_landmarks:
            sayac["yuz"] += 1

        kareler.append(_kareyi_cevir(sonuc, _YUZ_IND))

    yakala.release()

    if not kareler:
        return {"ad": ad, "durum": "kare_yok", "kare": 0}

    dizi = np.stack(kareler).astype(np.float32)        # (T, P, 3)
    bilgi = {}
    if normalize:
        dizi, bilgi = normalize_et(dizi)

    Path(cikti_yol).parent.mkdir(parents=True, exist_ok=True)
    np.save(cikti_yol, dizi)

    n = len(kareler)
    return {
        "ad": ad,
        "durum": "tamam",
        "kare": n,
        "nokta": dizi.shape[1],
        "vucut_oran": round(sayac["vucut"] / n, 4),
        "sol_el_oran": round(sayac["sol_el"] / n, 4),
        "sag_el_oran": round(sayac["sag_el"] / n, 4),
        "yuz_oran": round(sayac["yuz"] / n, 4),
        "en_az_bir_el_oran": round(max(sayac["sol_el"], sayac["sag_el"]) / n, 4),
        "sure_sn": round(time.perf_counter() - t0, 2),
        "omuz_genisligi": bilgi.get("omuz_genisligi_ortanca", ""),
    }


# --------------------------------------------------------------- orkestrasyon

def bolum_isle(bolum: str, isci: int, karmasiklik: int, secim: str,
               normalize: bool, sinir: int | None, bastan: bool,
               kare_atla: int) -> None:
    kaynak = HAM / bolum
    hedef = ISLENMIS / bolum
    rapor_yol = ISLENMIS / f"{bolum}_kalite.csv"

    if not kaynak.exists():
        print(f"[atla] {kaynak} yok. Önce veri indirilmeli "
              f"(src/veri_indir.py).")
        return

    videolar = sorted(kaynak.glob("*_color.mp4"))
    if not videolar:
        print(f"[atla] {kaynak} içinde video yok.")
        return

    hedef.mkdir(parents=True, exist_ok=True)

    gorevler = []
    atlanan = 0
    for v in videolar:
        cikti = hedef / (v.stem.replace("_color", "") + ".npy")
        if cikti.exists() and not bastan:
            atlanan += 1
            continue
        gorevler.append((str(v), str(cikti), normalize, kare_atla))

    if sinir:
        gorevler = gorevler[:sinir]

    print("=" * 64)
    print(f"BÖLÜM: {bolum}")
    print("=" * 64)
    print(f"  videolar        : {len(videolar)}")
    print(f"  zaten işlenmiş  : {atlanan} (atlanıyor)")
    print(f"  işlenecek       : {len(gorevler)}")
    print(f"  nokta seçimi    : {secim} -> {nokta_sayisi(secim)} nokta/kare")
    print(f"  normalizasyon   : {'kaydetmeden önce uygulanıyor' if normalize else 'HAM kaydediliyor (eğitimde uygulanacak)'}")
    print(f"  işçi süreç      : {isci}")
    print(f"  model karmaşıklığı: {karmasiklik}")
    print(f"  kare atlama     : {kare_atla} "
          f"(videolar 30 FPS -> işlenen {30 / kare_atla:.0f} FPS)")

    if not gorevler:
        print("  Yapılacak iş yok.")
        return

    satirlar = []
    basarisiz = []
    t0 = time.perf_counter()

    # Kalite raporu ARALIKLI yazılıyor, toplu halde sonda değil.
    # Sebebi acı deneyim: iş 8+ saat sürüyor ve yarıda kesilirse (bilgisayar
    # kapanır, kullanıcı durdurur) o ana kadarki bütün kalite ölçümleri
    # kaybolurdu - .npy dosyaları diskte kalırken onların el bulunma oranları
    # gidiyordu. Artık her satır tamamlandıkça yazılıyor ve 50 satırda bir
    # diske zorlanıyor.
    yeni_dosya = bastan or not rapor_yol.exists() or rapor_yol.stat().st_size == 0
    rapor = rapor_yol.open("w" if yeni_dosya else "a", newline="", encoding="utf-8")
    yazici = csv.DictWriter(rapor, fieldnames=RAPOR_ALANLARI, extrasaction="ignore")
    if yeni_dosya:
        yazici.writeheader()
        rapor.flush()

    try:
        with ProcessPoolExecutor(max_workers=isci,
                                 initializer=_isci_baslat,
                                 initargs=(karmasiklik, secim)) as havuz:
            isler = {havuz.submit(video_isle, g): g for g in gorevler}
            for i, is_ in enumerate(as_completed(isler), 1):
                try:
                    sonuc = is_.result()
                except Exception as hata:
                    basarisiz.append((isler[is_][0], repr(hata)))
                    continue

                if sonuc["durum"] != "tamam":
                    basarisiz.append((sonuc["ad"], sonuc["durum"]))
                else:
                    satirlar.append(sonuc)
                    yazici.writerow(sonuc)
                    if len(satirlar) % 50 == 0:
                        rapor.flush()

                if i % 25 == 0 or i == len(gorevler):
                    gecen = time.perf_counter() - t0
                    kalan = (len(gorevler) - i) / (i / gecen) if i else 0
                    print(f"\r  {i}/{len(gorevler)}  ({i / len(gorevler) * 100:5.1f}%)  "
                          f"{i / gecen:4.1f} video/s  kalan ~{kalan / 60:5.1f} dk   ",
                          end="", flush=True)
    finally:
        # Kesintide (Ctrl+C dahil) bile o ana kadarki satırlar diskte kalsın
        rapor.flush()
        rapor.close()
    print()
    print(f"  Kalite raporu: {rapor_yol.name} (+{len(satirlar)} satır)")

    ozet_yazdir(satirlar, basarisiz, time.perf_counter() - t0)


def ozet_yazdir(satirlar: list[dict], basarisiz: list, gecen: float) -> None:
    print("-" * 64)
    if not satirlar:
        print("  Hiçbir video işlenemedi.")
    else:
        kare = np.array([s["kare"] for s in satirlar])
        el = np.array([s["en_az_bir_el_oran"] for s in satirlar])
        vucut = np.array([s["vucut_oran"] for s in satirlar])
        print(f"  İşlenen video     : {len(satirlar)}")
        print(f"  Süre              : {gecen / 60:.1f} dakika "
              f"({len(satirlar) / gecen:.1f} video/saniye)")
        print(f"  Kare sayısı       : ortalama {kare.mean():.0f}, "
              f"en az {kare.min()}, en çok {kare.max()}")
        print(f"  Gövde bulunma     : ortalama %{vucut.mean() * 100:.1f}")
        print(f"  En az bir el      : ortalama %{el.mean() * 100:.1f}")
        print(f"    el oranı < %50  : {int((el < 0.5).sum())} video "
              f"(%{(el < 0.5).mean() * 100:.1f})")
        print(f"    el oranı = 0    : {int((el == 0).sum())} video")
        if (el < 0.5).any():
            print("  Not: el oranı düşük videolar eğitimde ayıklanmalı; "
                  "kalite raporundan süzülebilir.")
    if basarisiz:
        print(f"  BAŞARISIZ         : {len(basarisiz)} video")
        for ad, sebep in basarisiz[:5]:
            print(f"    {ad}: {sebep}")
        if len(basarisiz) > 5:
            print(f"    ... ve {len(basarisiz) - 5} tane daha")


# --------------------------------------------------------------- kendini test

def kendini_test() -> bool:
    """Normalizasyonun gerçekten konum ve ölçek bağımsızlığı sağladığını sınar.

    Veri gerekmez; yapay noktalarla çalışır. Mantık: aynı "işareti" iki farklı
    yerde ve iki farklı büyüklükte kurarsak, normalizasyondan sonra ikisi de
    AYNI sayıları vermeli.
    """
    print("=" * 64)
    print("NORMALİZASYON KENDİNİ TESTİ")
    print("=" * 64)
    rng = np.random.default_rng(0)
    P = nokta_sayisi("agiz")
    T = 20

    # Temel "iskelet": omuzlar -0.1 ve +0.1'de, geri kalan noktalar rastgele
    temel = rng.normal(0, 0.05, size=(T, P, 3)).astype(np.float32)
    temel[:, SOL_OMUZ, :2] = [-0.1, 0.0]
    temel[:, SAG_OMUZ, :2] = [0.1, 0.0]

    # A: merkezde, normal boy.  B: sağa-aşağı kaymış ve 2.5 kat büyük.
    a = temel.copy()
    b = temel.copy() * 2.5
    b[:, :, 0] += 0.3
    b[:, :, 1] += 0.15

    na, bilgi_a = normalize_et(a)
    nb, bilgi_b = normalize_et(b)

    fark = np.nanmax(np.abs(na - nb))
    print(f"  A ve B normalize edildikten sonra en büyük fark: {fark:.2e}")
    gecti1 = fark < 1e-4
    print(f"  [{'TAMAM' if gecti1 else 'HATA'}] konum ve ölçek bağımsızlığı")

    # Omuzlar arası mesafe normalizasyon sonrası 1 olmalı
    sol = na[:, SOL_OMUZ, :2]; sag = na[:, SAG_OMUZ, :2]
    mesafe = np.linalg.norm(sol - sag, axis=1)
    gecti2 = np.allclose(mesafe, 1.0, atol=1e-4)
    print(f"  Normalize sonrası omuz mesafesi: {mesafe.mean():.4f} (1.0 olmalı)")
    print(f"  [{'TAMAM' if gecti2 else 'HATA'}] ölçek birimi")

    # NaN'lar korunmalı, NaN olmayanlar NaN'a dönüşmemeli
    c = temel.copy()
    c[5:10, 33:54, :] = np.nan              # sol el 5 karede kayıp
    nc, _ = normalize_et(c)
    gecti3 = (np.isnan(nc) == np.isnan(c)).all()
    print(f"  [{'TAMAM' if gecti3 else 'HATA'}] NaN deseni korunuyor "
          f"(eksik: {int(np.isnan(c).any(axis=2).sum())} nokta-kare)")

    # Omuz hiç bulunamazsa çökmemeli
    d = temel.copy()
    d[:, [SOL_OMUZ, SAG_OMUZ], :] = np.nan
    nd, bilgi_d = normalize_et(d)
    gecti4 = bilgi_d["durum"] == "omuz_yok"
    print(f"  [{'TAMAM' if gecti4 else 'HATA'}] omuzsuz video çökmüyor "
          f"(durum: {bilgi_d['durum']})")

    hepsi = all([gecti1, gecti2, gecti3, gecti4])
    print("-" * 64)
    print("SONUÇ: " + ("tüm sınamalar geçti." if hepsi else "SINAMA BAŞARISIZ."))
    return hepsi


# --------------------------------------------------------------- ana akış

def gunluge_yonlendir(yol: str) -> None:
    """Cikti ve hata akisini dosyaya yonlendirir (isletim sistemi seviyesinde).

    Konsolsuz calistirmada (pythonw.exe) sys.stdout ve sys.stderr yoktur, ">"
    ile kabuk yonlendirmesi de yapilamaz. Bu fonksiyon dosya tanimlayicilarini
    (fd 1 ve 2) dogrudan dosyaya baglar. Python'un print cagrilari da,
    MediaPipe'in C++ katmanindan gelen uyarilar da ayni dosyaya duser.

    Neden pythonw: is bes kez Ctrl+C / konsol kapanma olayiyla oldu
    (0xC000013A). Konsolu olmayan surece konsol sinyali gonderilemez.
    """
    import io
    dosya = open(yol, "ab", buffering=0)
    os.dup2(dosya.fileno(), 1)
    os.dup2(dosya.fileno(), 2)
    sys.stdout = io.TextIOWrapper(io.FileIO(1, "wb", closefd=False),
                                  encoding="utf-8", errors="replace",
                                  write_through=True)
    sys.stderr = io.TextIOWrapper(io.FileIO(2, "wb", closefd=False),
                                  encoding="utf-8", errors="replace",
                                  write_through=True)


def ctrl_c_bagisikligi() -> bool:
    """Sureci Ctrl+C / Ctrl+Break sinyallerine karsi bagisik yapar (yalniz Windows).

    Neden gerekli: bu is 14 saat suruyor ve dort kez yarida oldu. Dorduncusunde
    Gorev Zamanlayici'nin kaydettigi sonuc kodu sebebi gosterdi:
    3221225786 = 0xC000013A = STATUS_CONTROL_C_EXIT, yani surece Ctrl+C geldi.
    Windows'ta ayni konsola bagli butun surecler bu sinyali alir; baska bir
    terminal komutu bitince uzun suren is de birlikte oluyordu.

    SetConsoleCtrlHandler(None, TRUE) cagrisi, sureci ve ondan dogan isci
    surecleri bu sinyali YOK SAYACAK hale getirir.

    DIKKAT: bu acikken is Ctrl+C ile durdurulamaz. Bu yuzden varsayilan olarak
    KAPALI; sadece --kesintisiz verildiginde devreye girer (zamanlanmis gorev
    boyle cagiriyor). Durdurmak icin:  schtasks /End /TN TID_nokta_cikar
    """
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        # ikinci arguman TRUE: "Ctrl olaylarini yok say"
        return bool(ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True))
    except Exception:
        return False


def main() -> None:
    c = argparse.ArgumentParser(
        description="AUTSL videolarından MediaPipe noktalarını çıkarır")
    c.add_argument("--bolum", choices=["train", "val", "test", "hepsi"],
                   help="Hangi bölüm işlensin")
    c.add_argument("--isci", type=int, default=max(1, (os.cpu_count() or 4) // 3),
                   help="Eş zamanlı işçi süreç sayısı (her biri ~0,5 GB RAM kullanır)")
    c.add_argument("--karmasiklik", type=int, default=1, choices=[0, 1, 2],
                   help="MediaPipe model karmaşıklığı (varsayılan 1)")
    c.add_argument("--nokta", choices=["yok", "agiz", "tam"], default="agiz",
                   help="Hangi noktalar saklansın (varsayılan agiz: 115 nokta)")
    c.add_argument("--normalize", action="store_true",
                   help="Normalizasyonu kaydetmeden önce uygula "
                        "(varsayılan: ham kaydet, eğitimde normalize et)")
    c.add_argument("--kare-atla", type=int, default=1,
                   help="Her kaçıncı kare işlensin. 1 = hepsi (30 FPS), "
                        "2 = her ikincisi (15 FPS, canlı kameranın hızı). "
                        "Zamanı yarıya indirir ama zamansal ayrıntı kaybeder")
    c.add_argument("--sinir", type=int, default=None,
                   help="En fazla kaç video işlensin (deneme için)")
    c.add_argument("--bastan", action="store_true",
                   help="Zaten işlenmiş videoları da yeniden işle")
    c.add_argument("--gunluk", type=str, default=None,
                   help="Cikti ve hatalari bu dosyaya yonlendir "
                        "(konsolsuz calistirma icin sart: pythonw.exe)")
    c.add_argument("--kesintisiz", action="store_true",
                   help="Ctrl+C sinyallerini yok say (uzun toplu islerde kazara "
                        "kesilmeyi onler). Durdurmak icin sureci sonlandirmak gerekir")
    c.add_argument("--kendini-test", action="store_true",
                   help="Normalizasyon fonksiyonunu sına (veri gerekmez)")
    arg = c.parse_args()

    if arg.gunluk:
        gunluge_yonlendir(arg.gunluk)
        cizgi = "=" * 66
        simdi = time.strftime("%Y-%m-%d %H:%M:%S")
        print(f"\n{cizgi}\n[baslangic] {simdi}  konsolsuz calistirma, "
              f"cikti bu dosyaya yazilacak\n{cizgi}")

    if arg.kesintisiz:
        if ctrl_c_bagisikligi():
            print("[bilgi] Ctrl+C bagisikligi acik. Durdurmak icin: "
                  "schtasks /End /TN TID_nokta_cikar")
        else:
            print("[uyari] Ctrl+C bagisikligi kurulamadi, is kesilebilir.")

    if arg.kendini_test:
        sys.exit(0 if kendini_test() else 1)

    if not arg.bolum:
        c.error("--bolum gerekli (ya da --kendini-test kullan)")

    bolumler = ["val", "test", "train"] if arg.bolum == "hepsi" else [arg.bolum]
    for b in bolumler:
        bolum_isle(b, arg.isci, arg.karmasiklik, arg.nokta,
                   arg.normalize, arg.sinir, arg.bastan, arg.kare_atla)
        print()


if __name__ == "__main__":
    main()
