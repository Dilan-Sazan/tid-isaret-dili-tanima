"""
AUTSL veri setini indirir ve açar
=================================

Kullanım
--------
  .venv\\Scripts\\python src\\veri_indir.py                  # indir + aç + doğrula
  .venv\\Scripts\\python src\\veri_indir.py --baglanti 4      # daha az eş zamanlı bağlantı
  .venv\\Scripts\\python src\\veri_indir.py --sadece-dogrula   # indirme yok, diskteki veriyi denetle
  .venv\\Scripts\\python src\\veri_indir.py --parcalari-sakla  # geçici parçaları silme

Kaynak seçimi: neden resmî sunucu değil?
----------------------------------------
İki kaynak var ve ikisini de ölçtüm:

1. RESMİ (ChaLearn LAP, data.chalearnlap.cvc.uab.cat)
   - Bölünmüş ve ZipCrypto ile şifreli arşivler (şifreler aşağıda, herkese açık).
   - İçinde RGB + DERİNLİK videoları var: toplam 22,66 GB. Derinliği kullanmıyoruz.
   - Ölçülen hız: 0,19 MB/s  ->  22,66 GB için yaklaşık 33 SAAT.

2. AYNA (Hugging Face, aipieces/AUTSL -> AUTSL.zip)  <- KULLANILAN
   - Tek parça, 13,21 GB, ŞİFRESİZ.
   - Sadece *_color.mp4 (36.302 video), derinlik videosu hiç yok.
   - Dört etiket CSV'si de içinde (val_labels.csv dahil).
   - Ölçülen hız: 8 bağlantıyla 5,13 MB/s  ->  yaklaşık 44 DAKİKA.

Aynaya körlemesine güvenilmedi. İndirmeden önce, HTTP aralık istekleriyle zip'in
yalnızca dosya dizini (4,5 MB) okunarak içerik doğrulandı:
  - train 28.142 / val 4.418 / test 3.742  = 36.302 video
  - bu sayılar resmî etiket CSV'leriyle BİREBİR uyuşuyor
  - 31 / 6 / 6 kişi; bölümler arasında ortak kişi YOK (kişi bağımsız bölünme doğru)
  - 43 imzacının tamamı mevcut

Tezde atıf resmî AUTSL makalesine verilir; ayna yalnızca indirme kolaylığı içindir.

Resmî kaynağın bilgileri (yedek olarak kayıt)
---------------------------------------------
  https://data.chalearnlap.cvc.uab.cat/AuTSL/data/train/train_set_vfbha39.zip.001-018
  https://data.chalearnlap.cvc.uab.cat/AuTSL/data/validation/val_set_bjhfy68.zip.001-003
  https://data.chalearnlap.cvc.uab.cat/AuTSL/data/test/test_set_xsaft57.zip.001-003
  Şifreler: train MdG3z6Eh1t | val bhRY5B9zS2 | test ds6Kvdus3o | val etiket zYX5W7fZ
  Not: Veri sayfalarında yazan eski IP (158.109.8.102) artık yanıt vermiyor.
  Not: Bu arşivler ZipCrypto kullanır (AES değil), bu yüzden Windows'un kendi
       tar.exe (bsdtar) aracı --passphrase ile açabilir; 7-Zip gerekmez.
"""

from __future__ import annotations

import argparse
import collections
import csv
import re
import shutil
import sys
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

PROJE_KOK = Path(__file__).resolve().parent.parent
VERI = PROJE_KOK / "data"
HAM = VERI / "raw"
ETIKET = VERI / "labels"
GECICI = VERI / "_indirme"

ZIP_URL = ("https://huggingface.co/datasets/aipieces/AUTSL/resolve/main/AUTSL.zip")
ZIP_ADI = "AUTSL.zip"
PARCA_BOYUT = 64 * 1024 * 1024          # 64 MB'lik parçalar: sürdürülebilirlik için
BOLUM_HEDEF = {"train": "train", "val": "val", "test": "test"}


# --------------------------------------------------------------- yardımcılar

def insan(bayt: float) -> str:
    for birim in ("B", "KB", "MB", "GB"):
        if bayt < 1024 or birim == "GB":
            return f"{bayt:.1f} {birim}"
        bayt /= 1024
    return f"{bayt:.1f} GB"


def uzak_boyut(url: str) -> int:
    with urllib.request.urlopen(
            urllib.request.Request(url, method="HEAD"), timeout=30) as y:
        return int(y.headers["Content-Length"])


# --------------------------------------------------------------- indirme

class Ilerleme:
    """İş parçacıkları arasında paylaşılan ilerleme sayacı."""

    def __init__(self, toplam: int, basta_inen: int = 0):
        self.toplam = toplam
        self.inen = basta_inen
        self.oturumda = 0
        self.kilit = threading.Lock()
        self.t0 = time.perf_counter()

    def ekle(self, bayt: int) -> None:
        with self.kilit:
            self.inen += bayt
            self.oturumda += bayt
            gecen = time.perf_counter() - self.t0
            hiz = self.oturumda / gecen / 1048576 if gecen > 0 else 0
            kalan = (self.toplam - self.inen) / (hiz * 1048576) if hiz > 0 else 0
            print(f"\r  {self.inen / self.toplam * 100:5.1f}%  "
                  f"{insan(self.inen)} / {insan(self.toplam)}  "
                  f"{hiz:5.2f} MB/s  kalan ~{kalan / 60:4.0f} dk    ",
                  end="", flush=True)


def parca_indir(sira: int, basla: int, bitir: int, klasor: Path,
                ilerleme: Ilerleme, deneme_hakki: int = 8) -> None:
    """Dosyanın [basla, bitir] aralığını indirip parça dosyasına yazar.

    Üç kademeli dayanıklılık - ilk sürümde bunlar yoktu ve 197 parçanın 114'ü
    yarım indiği için indirme çöktü:

    1. PARÇA ATLAMA: parça zaten tamsa hiç indirilmez (kesilen indirme kaldığı
       yerden devam eder).
    2. PARÇA İÇİ SÜRDÜRME: yarım kalan parça silinmez; `.yarim` dosyasının
       boyutuna bakılıp aralığın kalanı istenir. 60 MB inip kesilmişse sadece
       kalan 4 MB tekrar istenir.
    3. TEKRAR DENEME: sunucu bağlantıyı kesmişse artan beklemeyle (2, 4, 8...
       saniye) yeniden denenir.

    Dikkat edilen bir incelik: bağlantı yarıda kesildiğinde `read()` hata
    FIRLATMAZ, sadece boş döner - yani yarım veri sessizce "bitmiş" görünür.
    Bu yüzden her denemeden sonra boyut kontrol ediliyor.
    """
    hedef = klasor / f"parca_{sira:05d}.bin"
    beklenen = bitir - basla + 1
    if hedef.exists() and hedef.stat().st_size == beklenen:
        return                                          # zaten tam

    gecici = hedef.with_suffix(".yarim")
    son_hata: Exception | None = None

    for deneme in range(1, deneme_hakki + 1):
        mevcut = gecici.stat().st_size if gecici.exists() else 0
        if mevcut > beklenen:                           # bozuk, baştan al
            gecici.unlink()
            mevcut = 0
        if mevcut == beklenen:
            break

        try:
            istek = urllib.request.Request(
                ZIP_URL, headers={"Range": f"bytes={basla + mevcut}-{bitir}"})
            with urllib.request.urlopen(istek, timeout=120) as yanit:
                # 206 = sunucu aralığı kabul etti. 200 dönerse aralığı yok saymış,
                # baştaki baytları tekrar gönderiyor demektir; eklemek dosyayı bozar.
                if mevcut and yanit.status != 206:
                    gecici.unlink(missing_ok=True)
                    mevcut = 0
                with open(gecici, "ab" if mevcut else "wb") as dosya:
                    while True:
                        veri = yanit.read(1024 * 256)
                        if not veri:
                            break
                        dosya.write(veri)
                        ilerleme.ekle(len(veri))
        except Exception as hata:
            son_hata = hata

        if gecici.exists() and gecici.stat().st_size == beklenen:
            break                                       # tamamlandı

        if deneme < deneme_hakki:
            time.sleep(min(2 ** deneme, 30))

    if not gecici.exists() or gecici.stat().st_size != beklenen:
        boyut = gecici.stat().st_size if gecici.exists() else 0
        raise RuntimeError(
            f"parça {sira}: {deneme_hakki} denemede tamamlanamadı "
            f"({boyut}/{beklenen} bayt)"
            + (f", son hata: {son_hata!r}" if son_hata else ""))

    gecici.replace(hedef)


def arsivi_indir(baglanti: int) -> Path:
    """AUTSL.zip'i paralel parçalar hâlinde indirir ve birleştirir."""
    GECICI.mkdir(parents=True, exist_ok=True)
    parca_klasor = GECICI / "parcalar"
    parca_klasor.mkdir(exist_ok=True)
    birlesik = GECICI / ZIP_ADI

    print(f"[1/4] Arşiv boyutu sorgulanıyor...")
    toplam = uzak_boyut(ZIP_URL)
    print(f"      {insan(toplam)}")

    if birlesik.exists() and birlesik.stat().st_size == toplam:
        print(f"      Arşiv zaten tam indirilmiş: {birlesik.name}")
        return birlesik

    # Aralıkları hazırla
    araliklar = []
    basla = 0
    while basla < toplam:
        bitir = min(basla + PARCA_BOYUT - 1, toplam - 1)
        araliklar.append((len(araliklar), basla, bitir))
        basla = bitir + 1

    hazir = sum(1 for s, b, bt in araliklar
                if (parca_klasor / f"parca_{s:05d}.bin").exists()
                and (parca_klasor / f"parca_{s:05d}.bin").stat().st_size == bt - b + 1)
    # Tamamlanmış parçalar ve yarım kalmışlar: ikisi de indirilmiş sayılır,
    # yoksa ilerleme yüzdesi olduğundan düşük görünür.
    inen_bayt = sum(p.stat().st_size for p in parca_klasor.iterdir()
                    if p.suffix in (".bin", ".yarim"))

    print(f"[2/4] {len(araliklar)} parça, {baglanti} eş zamanlı bağlantı")
    if hazir:
        print(f"      {hazir} parça zaten indirilmiş, kaldığı yerden devam ediliyor")

    ilerleme = Ilerleme(toplam, inen_bayt)
    hatalar = []
    with ThreadPoolExecutor(max_workers=baglanti) as havuz:
        isler = {havuz.submit(parca_indir, s, b, bt, parca_klasor, ilerleme): s
                 for s, b, bt in araliklar}
        for is_ in as_completed(isler):
            try:
                is_.result()
            except Exception as hata:
                hatalar.append((isler[is_], hata))
    print()

    if hatalar:
        print(f"      [uyarı] {len(hatalar)} parça inemedi. İlk hata: {hatalar[0][1]}")
        print(f"      Scripti tekrar çalıştır; tamamlanan parçalar atlanacak.")
        sys.exit(1)

    print(f"[3/4] Parçalar birleştiriliyor -> {birlesik.name}")
    with open(birlesik, "wb") as cikti:
        for s, _, _ in araliklar:
            p = parca_klasor / f"parca_{s:05d}.bin"
            with open(p, "rb") as giris:
                shutil.copyfileobj(giris, cikti, length=8 * 1024 * 1024)
    if birlesik.stat().st_size != toplam:
        sys.exit(f"[hata] Birleşik arşiv boyutu yanlış: "
                 f"{birlesik.stat().st_size} != {toplam}")
    print(f"      Tamam: {insan(birlesik.stat().st_size)}")
    return birlesik


# --------------------------------------------------------------- çıkarma

def arsivi_ac(zip_yolu: Path) -> dict[str, int]:
    """Videoları data/raw/{train,val,test}/ içine, CSV'leri data/labels/ içine açar.

    Arşivdeki yapı: AUTSL/train/signerX_sampleY_color.mp4
    Bizim yapımız : data/raw/train/signerX_sampleY_color.mp4
    Yani "AUTSL/" ön eki atılıyor, dosyalar düz duruyor.
    """
    print(f"[4/4] Arşiv açılıyor")
    sayac = collections.Counter()
    ETIKET.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_yolu) as z:
        girdiler = [b for b in z.infolist() if not b.is_dir()]
        toplam = len(girdiler)
        t0 = time.perf_counter()

        for i, bilgi in enumerate(girdiler, 1):
            parcalar = bilgi.filename.split("/")
            ad = parcalar[-1]

            if ad.lower().endswith(".csv"):
                hedef = ETIKET / ad
            elif len(parcalar) >= 3 and parcalar[1] in BOLUM_HEDEF:
                hedef = HAM / BOLUM_HEDEF[parcalar[1]] / ad
                sayac[parcalar[1]] += 1
            else:
                sayac["siniflandirilamadi"] += 1
                continue

            hedef.parent.mkdir(parents=True, exist_ok=True)
            if hedef.exists() and hedef.stat().st_size == bilgi.file_size:
                continue                           # zaten açılmış, atla

            with z.open(bilgi) as kaynak, open(hedef, "wb") as cikti:
                shutil.copyfileobj(kaynak, cikti, length=1024 * 1024)

            if i % 500 == 0 or i == toplam:
                gecen = time.perf_counter() - t0
                print(f"\r      {i}/{toplam} dosya  ({i / toplam * 100:5.1f}%)  "
                      f"{i / gecen:5.0f} dosya/s    ", end="", flush=True)
    print()
    return dict(sayac)


# --------------------------------------------------------------- doğrulama

def etiketleri_oku(dosya: Path) -> dict[str, int]:
    """signerX_sampleY -> sınıf numarası eşlemesi."""
    eslem = {}
    if not dosya.exists():
        return eslem
    with dosya.open(encoding="utf-8") as f:
        for satir in csv.reader(f):
            if len(satir) >= 2 and satir[0] and not satir[0].startswith("signer_"):
                try:
                    eslem[satir[0].strip()] = int(satir[1])
                except ValueError:
                    continue                       # başlık satırı
    return eslem


def dogrula() -> bool:
    """Diskteki veriyi etiketlerle karşılaştırır ve kişi bağımsızlığı denetler."""
    print("=" * 64)
    print("DOĞRULAMA")
    print("=" * 64)

    sinif_dosya = ETIKET / "SignList_ClassId_TR_EN.csv"
    if sinif_dosya.exists():
        with sinif_dosya.open(encoding="utf-8") as f:
            siniflar = [s for s in csv.reader(f)][1:]
        print(f"Sınıf listesi      : {len(siniflar)} işaret "
              f"(örnek: {siniflar[0][1]} = {siniflar[0][2]})")
    else:
        print("Sınıf listesi      : BULUNAMADI")

    tamam = True
    kisiler: dict[str, set[int]] = {}
    for bolum, etiket_ad in (("train", "train_labels.csv"),
                             ("val", "val_labels.csv"),
                             ("test", "test_labels.csv")):
        klasor = HAM / bolum
        videolar = sorted(klasor.glob("*_color.mp4")) if klasor.exists() else []
        etiketler = etiketleri_oku(ETIKET / etiket_ad)

        print(f"\n--- {bolum} ---")
        print(f"  diskteki video   : {len(videolar)}")
        print(f"  etiket satırı    : {len(etiketler)}")

        if not videolar:
            print("  [eksik] Hiç video yok.")
            tamam = False
            continue

        # Her videonun etiketi var mı?
        anahtarlar = {v.name.replace("_color.mp4", "") for v in videolar}
        etiketsiz = anahtarlar - set(etiketler)
        videosuz = set(etiketler) - anahtarlar
        print(f"  etiketi olmayan  : {len(etiketsiz)}")
        print(f"  videosu olmayan  : {len(videosuz)}")
        if etiketsiz or videosuz:
            tamam = False
            if etiketsiz:
                print(f"    örnek: {sorted(etiketsiz)[:3]}")
            if videosuz:
                print(f"    örnek: {sorted(videosuz)[:3]}")

        # Kişi numaraları
        k = {int(m.group(1)) for a in anahtarlar if (m := re.match(r"signer(\d+)_", a))}
        kisiler[bolum] = k
        print(f"  kişi sayısı      : {len(k)}")

        # Sınıf dağılımı: kaç farklı işaret var?
        gorulen = {etiketler[a] for a in anahtarlar if a in etiketler}
        print(f"  farklı işaret    : {len(gorulen)}")

    if len(kisiler) == 3:
        print("\n--- kişi bağımsızlığı ---")
        cakisma = False
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            ortak = kisiler[a] & kisiler[b]
            print(f"  {a} ∩ {b}: {sorted(ortak) if ortak else 'boş'}")
            if ortak:
                cakisma = True
        if cakisma:
            print("  [HATA] Bölümler arasında ortak kişi var! Veri sızıntısı riski.")
            tamam = False
        else:
            print("  [tamam] Hiçbir kişi iki bölümde birlikte yok.")

    print("\n" + "=" * 64)
    print("SONUÇ: " + ("veri hazır ve tutarlı." if tamam
                       else "eksik ya da tutarsız parça var, yukarıya bak."))
    return tamam


# --------------------------------------------------------------- ana akış

def main() -> None:
    c = argparse.ArgumentParser(
        description="AUTSL veri setini indirir, açar ve doğrular")
    c.add_argument("--baglanti", type=int, default=4,
                   help="Eş zamanlı bağlantı sayısı. Ölçümde 8 bağlantı en yüksek "
                        "hızı verdi (5,1 MB/s) ama sunucu bağlantıları kesip "
                        "parçaları yarım bıraktı; 4 bağlantı neredeyse aynı hızda "
                        "(4,8 MB/s) ve daha kararlı, bu yüzden varsayılan 4")
    c.add_argument("--sadece-dogrula", action="store_true",
                   help="İndirme/açma yapma, sadece diskteki veriyi denetle")
    c.add_argument("--parcalari-sakla", action="store_true",
                   help="İş bittikten sonra geçici parça dosyalarını silme")
    arg = c.parse_args()

    if arg.sadece_dogrula:
        sys.exit(0 if dogrula() else 1)

    t0 = time.perf_counter()
    zip_yolu = arsivi_indir(arg.baglanti)
    sayac = arsivi_ac(zip_yolu)
    print(f"\nAçılan video sayısı: {sayac}")
    print(f"Toplam süre: {(time.perf_counter() - t0) / 60:.1f} dakika\n")

    basarili = dogrula()

    if basarili and not arg.parcalari_sakla:
        print("\nGeçici dosyalar siliniyor "
              "(13,2 GB arşiv + parçalar; videolar data/raw/ içinde kalıyor)")
        shutil.rmtree(GECICI, ignore_errors=True)
        print("Silindi.")
    elif not basarili:
        print("\nDoğrulama başarısız olduğu için geçici arşiv SİLİNMEDİ; "
              "tekrar açmayı denemek için saklanıyor.")

    sys.exit(0 if basarili else 1)


if __name__ == "__main__":
    main()
