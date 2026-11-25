"""
Nokta dizilerini tek dosyada paketler (Colab'a taşımak için)
============================================================

Kullanım
--------
  .venv\\Scripts\\python src\\paketle.py --bolum val
  .venv\\Scripts\\python src\\paketle.py --bolum hepsi --yarim
  .venv\\Scripts\\python src\\paketle.py --bolum val --dogrula    # paketi aç ve karşılaştır
  .venv\\Scripts\\python src\\paketle.py --hassasiyet-olc         # float16 kaybı ne kadar?

Neden gerekli?
--------------
Eğitim maliyeti ölçüldü: 28.142 örnekle bir devir bu makinede ~20 dakika,
40 devir ~13 saat, üç model karşılaştırması ~40 saat. Yerel eğitim gerçekçi
değil; CLAUDE.md'nin öngördüğü gibi ağır eğitim Colab'da yapılacak.

Colab'a veri taşımanın yolu Google Drive. Ama 36.302 ayrı küçük dosyayı
Drive'a yüklemek (ve Colab'dan okumak) dosya başına ek yük yüzünden işkence
olur. Paketleme bu yüzden gerekli.

DİKKAT: paketleme HIZ için değil TRANSFER için. Profilleme `np.load`un örnek
başına sadece 0,81 ms olduğunu gösterdi, yani yerel okuma zaten hızlı.
İlk varsayımım "dosya okuma yavaş" idi ve ölçüm onu çürüttü.

Biçim
-----
Bölüm başına tek `.npz`:
  veri       (toplam_kare, 115, 3)  uç uca eklenmiş bütün diziler
  baslangic  (N,)   her videonun `veri` içindeki başlangıç satırı
  uzunluk    (N,)   her videonun kare sayısı
  ad         (N,)   signerX_sampleY
  etiket     (N,)   AUTSL sınıf numarası (etiket yoksa -1)

Videolar farklı uzunlukta olduğu için dikdörtgen bir dizi kullanılmıyor;
en uzun videoya göre doldurmak (114 kare) ortalama 60 karelik veriyi neredeyse
iki katına çıkarırdı.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

PROJE_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE_KOK / "src"))

from veri_kumesi import etiketleri_oku                     # noqa: E402

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

ISLENMIS = PROJE_KOK / "data" / "processed"


def insan(bayt: float) -> str:
    for birim in ("B", "KB", "MB", "GB"):
        if bayt < 1024 or birim == "GB":
            return f"{bayt:.1f} {birim}"
        bayt /= 1024
    return f"{bayt:.1f} GB"


def paketle(bolum: str, yarim: bool, sikistir: bool) -> Path | None:
    klasor = ISLENMIS / bolum
    dosyalar = sorted(klasor.glob("*.npy")) if klasor.exists() else []
    if not dosyalar:
        print(f"[atla] {bolum}: işlenmiş veri yok.")
        return None

    try:
        etiketler = etiketleri_oku(bolum)
    except FileNotFoundError:
        etiketler = {}

    print("=" * 66)
    print(f"BÖLÜM: {bolum}  ({len(dosyalar)} dosya)")
    print("=" * 66)

    t0 = time.perf_counter()
    t0_duvar = time.time()
    # BELLEK: eski surum butun dizileri listeye toplayip np.concatenate
    # yapiyordu; train icin tepe bellek ~2 x 2,3 GB oluyordu (makinede 4 GB
    # bos). Simdi iki gecis: (1) sadece basliklardan sekilleri oku (mmap,
    # veri RAM'e girmez), (2) cikti dosyasini diskte acip (open_memmap)
    # her diziyi dogrudan yerine yaz. Tepe bellek tek bir video kadar.
    baslangic, uzunluk, adlar, etiket_dizi = [], [], [], []
    imlec = 0
    ham_boyut = 0
    sekil_kuyrugu, kaynak_tur = None, None
    for i, y in enumerate(dosyalar, 1):
        d = np.load(y, mmap_mode="r")
        if sekil_kuyrugu is None:
            sekil_kuyrugu, kaynak_tur = d.shape[1:], d.dtype
        ham_boyut += y.stat().st_size
        baslangic.append(imlec)
        uzunluk.append(d.shape[0])
        adlar.append(y.stem)
        etiket_dizi.append(etiketler.get(y.stem, -1))
        imlec += d.shape[0]
        del d
        if i % 2000 == 0 or i == len(dosyalar):
            print(f"\r  başlık okunan: {i}/{len(dosyalar)}  ", end="", flush=True)
    print()

    # BICIM: buyuk dizi ayri bir .npy, indeks ayri bir .npz.
    # Sebebi bellek eslemesi (mmap): .npz icindeki dizi mmap'lenemez, once
    # tamamen RAM'e acilir. Train paketi ~2,3 GB olacak; ne bu makinede
    # (2 GB bos) ne de Colab'da bunu RAM'e almak istiyoruz. Ayri .npy
    # mmap_mode="r" ile aciliyor ve sadece okunan dilim bellege giriyor.
    # Sikistirmadan vazgecildi cunku olculen kazanc sadece 1,15 kattı ve
    # sikistirilmis dizi mmap'lenemiyor.
    ek = "_f16" if yarim else ""
    veri_yol = ISLENMIS / f"paket_{bolum}{ek}_veri.npy"
    indeks_yol = ISLENMIS / f"paket_{bolum}{ek}_indeks.npz"
    veri = np.lib.format.open_memmap(
        veri_yol, mode="w+", dtype=np.float16 if yarim else kaynak_tur,
        shape=(imlec, *sekil_kuyrugu))
    for i, (y, b, u) in enumerate(zip(dosyalar, baslangic, uzunluk), 1):
        veri[b:b + u] = np.load(y)
        if i % 2000 == 0 or i == len(dosyalar):
            print(f"\r  yazılan: {i}/{len(dosyalar)}  ", end="", flush=True)
    print()
    veri.flush()
    np.savez(indeks_yol,
             baslangic=np.array(baslangic, dtype=np.int64),
             uzunluk=np.array(uzunluk, dtype=np.int32),
             ad=np.array(adlar),
             etiket=np.array(etiket_dizi, dtype=np.int32),
             # Paketlemenin BASLADIGI an. Dogrulamada sart: paketleme 37
             # saniye suruyor, dosya listesi basta aliniyor, paket sonda
             # yaziliyor. Paketin mtime'ini olcut almak, paketleme SIRASINDA
             # uretilen dosyalari yanlislikla "eksik" gosteriyordu.
             paketleme_baslangici=np.array([t0_duvar], dtype=np.float64))
    hedef = veri_yol

    gecen = time.perf_counter() - t0
    paket_boyut = veri_yol.stat().st_size + indeks_yol.stat().st_size
    print(f"  dizi şekli  : {veri.shape}  ({veri.dtype})")
    print(f"  ham toplam  : {insan(ham_boyut)}  ({len(dosyalar)} dosya)")
    print(f"  paket       : {insan(paket_boyut)}  (2 dosya: veri + indeks)")
    print(f"  süre        : {gecen:.1f} saniye")
    print(f"  yazıldı     : {veri_yol.name} + {indeks_yol.name}")
    return hedef


def paket_yollari(bolum: str, yarim: bool = False) -> tuple[Path, Path]:
    ek = "_f16" if yarim else ""
    return (ISLENMIS / f"paket_{bolum}{ek}_veri.npy",
            ISLENMIS / f"paket_{bolum}{ek}_indeks.npz")


def paketi_ac(bolum: str, yarim: bool = False, bellege_al: bool = False):
    """Paketi açar. Dönüş: (veri dizisi, ad -> (baslangic, uzunluk, etiket)).

    Varsayılan olarak BELLEK ESLEMESI kullanılıyor (mmap_mode="r"): dizinin
    tamamı RAM'e alınmıyor, sadece okunan dilimler sayfalanıyor. Train paketi
    ~2,3 GB olacağı için bu şart. `bellege_al=True` tamamını RAM'e alır;
    bolca RAM varsa (Colab) biraz daha hızlı olur.
    """
    veri_yol, indeks_yol = paket_yollari(bolum, yarim)
    if not veri_yol.exists() or not indeks_yol.exists():
        raise FileNotFoundError(
            f"Paket bulunamadı: {veri_yol.name} / {indeks_yol.name}. "
            f"Önce: python src/paketle.py --bolum {bolum}")

    veri = np.load(veri_yol, mmap_mode=None if bellege_al else "r")
    with np.load(indeks_yol, allow_pickle=False) as p:
        indeks = {str(ad): (int(b), int(u), int(e))
                  for ad, b, u, e in zip(p["ad"], p["baslangic"],
                                         p["uzunluk"], p["etiket"])}
    return veri, indeks


def dogrula(bolum: str, yarim: bool) -> bool:
    """Paketten çıkan diziler orijinal .npy dosyalarıyla aynı mı?"""
    veri_yol, indeks_yol = paket_yollari(bolum, yarim)
    if not veri_yol.exists():
        print(f"[hata] paket yok: {veri_yol.name}")
        return False

    print("=" * 66)
    print(f"DOĞRULAMA: {veri_yol.name}")
    print("=" * 66)
    t0 = time.perf_counter()
    veri, paket = paketi_ac(bolum, yarim)
    print(f"  paket açıldı: {len(paket)} video, "
          f"{time.perf_counter()-t0:.2f} saniye (bellek eşlemeli)")

    # Paketlemeden SONRA uretilen dosyalari "eksik" saymamak gerekiyor.
    # Nokta cikarma isi arka planda surerken paketlersek dosya sayisi
    # paketleme ile dogrulama arasinda artiyor; ilk surum bunu "PAKET BOZUK"
    # diye raporladi ve yanlis alarmdi. Paketin yazilma zamani olcut olarak
    # kullaniliyor: ondan sonra olusan dosyalar yeni, eksik degil.
    with np.load(indeks_yol, allow_pickle=False) as _p:
        paket_zamani = (float(_p["paketleme_baslangici"][0])
                        if "paketleme_baslangici" in _p.files
                        else indeks_yol.stat().st_mtime)
    dosyalar = sorted((ISLENMIS / bolum).glob("*.npy"))
    eksik, yeni_gelen = [], []
    for y in dosyalar:
        if y.stem in paket:
            continue
        (yeni_gelen if y.stat().st_mtime > paket_zamani else eksik).append(y.stem)

    print(f"  [{'TAMAM' if not eksik else 'HATA'}] paketleme anindaki butun "
          f"videolar pakette ({len(paket)} paketli, {len(eksik)} eksik)")
    if yeni_gelen:
        print(f"  [bilgi] paketlemeden sonra {len(yeni_gelen)} yeni dosya "
              f"uretilmis (cikarma isi suruyor); paketi yeniden olusturmak "
              f"gerekecek")

    # Ornekleme SADECE pakette olan dosyalardan yapilmali; aksi halde
    # paketlemeden sonra uretilmis bir dosya secilip KeyError atiyor.
    paketli_dosyalar = [y for y in dosyalar if y.stem in paket]
    rng = np.random.default_rng(0)
    ornek = rng.choice(len(paketli_dosyalar),
                       min(300, len(paketli_dosyalar)), replace=False)
    en_buyuk = 0.0
    sekil_hata = 0
    nan_hata = 0
    for i in ornek:
        y = paketli_dosyalar[int(i)]
        orijinal = np.load(y)
        b, u, _ = paket[y.stem]
        paketli = veri[b:b + u]
        if orijinal.shape != paketli.shape:
            sekil_hata += 1
            continue
        # NaN deseni korunmali: eksik nokta bilgisi veri icinde tasiniyor
        if not (np.isnan(orijinal) == np.isnan(paketli)).all():
            nan_hata += 1
        fark = np.nanmax(np.abs(orijinal.astype(np.float64)
                                - paketli.astype(np.float64)))
        if np.isfinite(fark):
            en_buyuk = max(en_buyuk, float(fark))

    print(f"  [{'TAMAM' if not sekil_hata else 'HATA'}] şekiller aynı "
          f"({len(ornek)} örnek, {sekil_hata} hata)")
    print(f"  [{'TAMAM' if not nan_hata else 'HATA'}] NaN deseni korunuyor "
          f"({nan_hata} hata)")
    esik = 1e-3 if yarim else 1e-9
    print(f"  [{'TAMAM' if en_buyuk <= esik else 'HATA'}] değerler aynı "
          f"(en büyük fark {en_buyuk:.2e}, eşik {esik:.0e})")

    hepsi = not eksik and not sekil_hata and not nan_hata and en_buyuk <= esik
    print("-" * 66)
    print("SONUÇ: " + ("paket güvenilir." if hepsi else "PAKET BOZUK."))
    return hepsi


def hassasiyet_olc() -> None:
    """float16'ya düşürmenin model girdisinde yarattığı hata ne kadar?

    Karar ölçümle verilsin diye: float16 paketi yarıya indirir (Colab'a yükleme
    süresi yarıya iner) ama hassasiyet kaybettirir. Kaybın büyüklüğünü
    MediaPipe'ın kendi titremesiyle karşılaştırmak gerekiyor - kayıp onun
    altındaysa pratikte görünmez.
    """
    from nokta_cikar import normalize_et
    from veri_kumesi import nan_doldur, zaman_ekseninde_ornekle

    dosyalar = sorted((ISLENMIS / "val").glob("*.npy"))[:150]
    if not dosyalar:
        print("Veri yok.")
        return

    print("=" * 66)
    print("float16'ya DÜŞÜRMENİN MALİYETİ")
    print("=" * 66)

    def temsil(d):
        n, _ = normalize_et(d.astype(np.float32))
        return zaman_ekseninde_ornekle(nan_doldur(n).reshape(d.shape[0], -1), 64)

    f_hata, titreme = [], []
    for y in dosyalar:
        d = np.load(y)
        a = temsil(d)
        b = temsil(d.astype(np.float16))
        f_hata.append(float(np.abs(a - b).max()))
        # MediaPipe'in kendi titremesi: ardisik kareler arasindaki degisim
        titreme.append(float(np.nanmedian(np.abs(np.diff(a, axis=0)))))

    f_hata = np.array(f_hata); titreme = np.array(titreme)
    print(f"  float16 hatası (model girdisinde, omuz birimi):")
    print(f"    ortalama {f_hata.mean():.2e}   en kötü {f_hata.max():.2e}")
    print(f"  MediaPipe'ın kendi kare-arası değişimi (ortanca):")
    print(f"    ortalama {titreme.mean():.2e}")
    oran = f_hata.mean() / max(titreme.mean(), 1e-12)
    print(f"\n  float16 hatası / doğal değişim = {oran:.1%}")
    if oran < 0.05:
        print("  -> Kayıp, verinin kendi doğal değişiminin %5'inin altında.")
        print("     float16 güvenle kullanılabilir; paket yarı boyuta iner.")
    elif oran < 0.2:
        print("  -> Kayıp görünür ama küçük. Yüklemeyi hızlandırmak öncelikse")
        print("     kullanılabilir, kritik ölçümlerde float32 tercih edilmeli.")
    else:
        print("  -> Kayıp fazla. float32 kullanılmalı.")


def main() -> None:
    c = argparse.ArgumentParser(description="Nokta dizilerini paketler")
    c.add_argument("--bolum", default="val",
                   choices=["train", "val", "test", "hepsi"])
    c.add_argument("--yarim", action="store_true",
                   help="float16 olarak paketle (yarı boyut, az hassasiyet kaybı)")
    c.add_argument("--sikistirma-yok", action="store_true",
                   help="Sıkıştırma uygulama (daha hızlı yazar, daha büyük dosya)")
    c.add_argument("--dogrula", action="store_true",
                   help="Paketi açıp orijinal dosyalarla karşılaştır")
    c.add_argument("--hassasiyet-olc", action="store_true",
                   help="float16'nın model girdisinde yarattığı hatayı ölç")
    arg = c.parse_args()

    if arg.hassasiyet_olc:
        hassasiyet_olc()
        return

    bolumler = ["val", "test", "train"] if arg.bolum == "hepsi" else [arg.bolum]
    for b in bolumler:
        if arg.dogrula:
            dogrula(b, arg.yarim)
        else:
            paketle(b, arg.yarim, not arg.sikistirma_yok)
        print()


if __name__ == "__main__":
    main()
