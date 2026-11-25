"""
Üretilmiş .npy dosyalarından veri kalitesini ölçer
=================================================

Kullanım
--------
  .venv\\Scripts\\python src\\kalite_olc.py --bolum val
  .venv\\Scripts\\python src\\kalite_olc.py --bolum hepsi
  .venv\\Scripts\\python src\\kalite_olc.py --bolum val --kisi-dokumu

Neden bu araç var?
------------------
`nokta_cikar.py` çalışırken kalite satırlarını kendisi yazıyor. Ama bu bir yan
ürün: iş yarıda kesilirse, ya da (bizim başımıza geldiği gibi) raporun aralıklı
yazılması sonradan eklenirse, bazı videoların `.npy` dosyası diskte olup kalite
ölçümü olmuyor.

Bu araç ölçümü .npy dosyalarının KENDİSİNDEN türetiyor. Mümkün olmasının sebebi
tasarım kararı: eksik noktalar sıfır değil **NaN** olarak kaydediliyor, yani
"bu karede sol el bulunamadı" bilgisi verinin içinde duruyor. MediaPipe'ı
yeniden çalıştırmak gerekmiyor; 36 bin videoyu yeniden işlemek saatler sürerdi,
bu araç dakikalar sürüyor.

Jüri açısından da farklı bir şey söylüyor: kalite raporu "çıkarma sırasında
tutulan bir kayıt" değil, veriden her an yeniden üretilebilen bir ölçüm.

Nokta dizilimi (nokta_cikar.py ile aynı olmak zorunda)
------------------------------------------------------
  0-32   : vücut (33)
  33-53  : sol el (21)
  54-74  : sağ el (21)
  75+    : yüz/dudak (seçime göre 0, 40 ya da 468)
"""

from __future__ import annotations

import argparse
import csv
import sys
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

PROJE_KOK = Path(__file__).resolve().parent.parent
ISLENMIS = PROJE_KOK / "data" / "processed"
ETIKET = PROJE_KOK / "data" / "labels"

VUCUT, SOL_EL, SAG_EL = slice(0, 33), slice(33, 54), slice(54, 75)
YUZ = slice(75, None)
SOL_OMUZ, SAG_OMUZ = 11, 12

ALANLAR = ["ad", "kisi", "kare", "nokta", "vucut_oran", "sol_el_oran",
           "sag_el_oran", "yuz_oran", "en_az_bir_el_oran", "iki_el_oran",
           "omuz_genisligi", "el_hareketi"]


def dosyayi_olc(yol: Path) -> dict | None:
    """Tek .npy dosyasından kalite ölçümlerini çıkarır."""
    try:
        d = np.load(yol)
    except Exception:
        return None
    if d.ndim != 3 or d.shape[0] == 0:
        return None

    T = d.shape[0]
    # Bir parça "bulundu" sayılır: o karede parçanın noktaları NaN değilse.
    # Parçanın ilk noktasına bakmak yeterli; MediaPipe parçayı ya tümüyle
    # verir ya hiç vermez (nokta_cikar.py parçayı bütün olarak NaN'lıyor).
    def oran(dilim) -> float:
        if d[:, dilim, :].shape[1] == 0:
            return 0.0
        return float((~np.isnan(d[:, dilim, 0])).any(axis=1).mean())

    sol_var = ~np.isnan(d[:, SOL_EL, 0]).all(axis=1)
    sag_var = ~np.isnan(d[:, SAG_EL, 0]).all(axis=1)

    sol = d[:, SOL_OMUZ, :2]
    sag = d[:, SAG_OMUZ, :2]
    omuz = np.linalg.norm(sol - sag, axis=1)
    omuz_ortanca = float(np.nanmedian(omuz)) if np.isfinite(omuz).any() else float("nan")

    # El noktalarının zaman içindeki oynaması: 0'a yakınsa el hiç kıpırdamıyor,
    # yani video bozuk ya da işaret yapılmamış olabilir.
    # Uyarı bastırma: bir sütunun TÜM kareleri NaN ise (el videoda hiç
    # bulunamadıysa) nanstd "Degrees of freedom <= 0" uyarısı basıyor. Sonuç
    # doğru (o sütun NaN kalıyor, ortalamaya katılmıyor), sadece 36 bin dosyada
    # ekranı doldurmasın diye susturuluyor.
    eller = d[:, 33:75, :2].reshape(T, -1)
    if T > 1:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hareket = float(np.nanmean(np.nanstd(eller, axis=0)))
        if not np.isfinite(hareket):
            hareket = 0.0
    else:
        hareket = 0.0

    ad = yol.stem
    kisi = ad.split("_")[0] if "_" in ad else ""

    return {
        "ad": ad,
        "kisi": kisi,
        "kare": T,
        "nokta": d.shape[1],
        "vucut_oran": round(oran(VUCUT), 4),
        "sol_el_oran": round(float(sol_var.mean()), 4),
        "sag_el_oran": round(float(sag_var.mean()), 4),
        "yuz_oran": round(oran(YUZ), 4),
        "en_az_bir_el_oran": round(float((sol_var | sag_var).mean()), 4),
        "iki_el_oran": round(float((sol_var & sag_var).mean()), 4),
        "omuz_genisligi": round(omuz_ortanca, 4) if np.isfinite(omuz_ortanca) else "",
        "el_hareketi": round(hareket, 5),
    }


def bolum_olc(bolum: str, kisi_dokumu: bool) -> list[dict]:
    klasor = ISLENMIS / bolum
    if not klasor.exists():
        print(f"[atla] {klasor} yok.")
        return []

    dosyalar = sorted(klasor.glob("*.npy"))
    print("=" * 66)
    print(f"BÖLÜM: {bolum}  ({len(dosyalar)} dosya)")
    print("=" * 66)
    if not dosyalar:
        return []

    satirlar = []
    bozuk = []
    for i, y in enumerate(dosyalar, 1):
        s = dosyayi_olc(y)
        if s is None:
            bozuk.append(y.name)
        else:
            satirlar.append(s)
        if i % 500 == 0 or i == len(dosyalar):
            print(f"\r  okunan: {i}/{len(dosyalar)}  ", end="", flush=True)
    print()

    if bozuk:
        print(f"  [dikkat] {len(bozuk)} dosya okunamadı ya da boş: {bozuk[:3]}")

    if not satirlar:
        return []

    cikti = ISLENMIS / f"{bolum}_kalite_turetilmis.csv"
    with cikti.open("w", newline="", encoding="utf-8") as f:
        yazici = csv.DictWriter(f, fieldnames=ALANLAR)
        yazici.writeheader()
        yazici.writerows(satirlar)
    print(f"  Yazıldı: {cikti.name}")

    ozet(satirlar, kisi_dokumu)
    return satirlar


def ozet(satirlar: list[dict], kisi_dokumu: bool) -> None:
    el = np.array([s["en_az_bir_el_oran"] for s in satirlar])
    iki = np.array([s["iki_el_oran"] for s in satirlar])
    kare = np.array([s["kare"] for s in satirlar])
    hareket = np.array([s["el_hareketi"] for s in satirlar])

    print("-" * 66)
    print(f"  Kare sayısı      : ortalama {kare.mean():.0f}  "
          f"(en az {kare.min()}, en çok {kare.max()})")
    print(f"  En az bir el     : ortalama %{el.mean() * 100:.1f}  "
          f"ortanca %{np.median(el) * 100:.1f}")
    print(f"  İki el birlikte  : ortalama %{iki.mean() * 100:.1f}")

    print("\n  El bulunma oranının dağılımı:")
    for alt, ust in [(0.0, 0.01), (0.01, 0.25), (0.25, 0.5),
                     (0.5, 0.75), (0.75, 0.95), (0.95, 1.01)]:
        n = int(((el >= alt) & (el < ust)).sum())
        cubuk = "#" * int(n / max(len(el), 1) * 40)
        print(f"    %{alt*100:3.0f}-%{ust*100:3.0f} : {n:>6} "
              f"(%{n/len(el)*100:5.1f}) {cubuk}")

    print("\n  Eğitimde ayıklanması düşünülebilecekler:")
    for esik in (0.0, 0.25, 0.5):
        n = int((el <= esik).sum())
        print(f"    el oranı <= %{esik*100:3.0f} : {n:>6} video "
              f"(%{n/len(el)*100:.1f})")
    kipirdamayan = int((hareket < 0.005).sum())
    print(f"    el neredeyse hiç oynamıyor: {kipirdamayan} video")

    if kisi_dokumu:
        print("\n  Kişi bazında el bulunma oranı (düşükten yükseğe):")
        kisi = defaultdict(list)
        for s in satirlar:
            kisi[s["kisi"]].append(s["en_az_bir_el_oran"])
        for ad, degerler in sorted(kisi.items(), key=lambda x: np.mean(x[1])):
            v = np.array(degerler)
            print(f"    {ad:12s} {len(v):>5} video  ortalama %{v.mean()*100:5.1f}  "
                  f"(%{(v<0.5).mean()*100:4.1f}'i %50 altında)")


def main() -> None:
    c = argparse.ArgumentParser(
        description="Üretilmiş .npy dosyalarından veri kalitesini ölçer")
    c.add_argument("--bolum", required=True,
                   choices=["train", "val", "test", "hepsi"])
    c.add_argument("--kisi-dokumu", action="store_true",
                   help="Kişi bazında döküm de yazdır (hangi kişinin videoları sorunlu)")
    arg = c.parse_args()

    bolumler = ["train", "val", "test"] if arg.bolum == "hepsi" else [arg.bolum]
    for b in bolumler:
        bolum_olc(b, arg.kisi_dokumu)
        print()


if __name__ == "__main__":
    main()
