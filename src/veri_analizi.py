"""
Veri analizi (EDA)
==================

Kullanım
--------
  .venv\\Scripts\\python src\\veri_analizi.py --bolum val
  .venv\\Scripts\\python src\\veri_analizi.py --bolum hepsi

Üretilenler
-----------
  reports/veri_analizi_{bolum}.png   : dört panelli özet grafik
  reports/veri_analizi_{bolum}.json  : sayısal özet

Ne işe yarıyor?
---------------
İki amacı var. Birincisi tezin veri bölümü için sayı ve grafik üretmek.
İkincisi daha önemli: VERDİĞİMİZ BİR KARARI SINAMAK.

Dizi uzunluğunu önce 48 kare seçmiştik; gerekçesi ilk beş videoda görülen
"ortalama ~48 kare" gözlemiydi. Bu modül dağılımın tamamına baktı ve seçimin
YANLIŞ olduğunu gösterdi: 3.441 videonun ortancası 60 kare, yani 48 hedefi
videoların %81'ini sıkıştırıyordu (en kötü 2,38 kat). Uzunluk 64'e çekildi.
Modül şimdi 64'ü sınıyor; train bölümü çıkarıldığında dağılım değişirse
burada yine görünecek.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJE_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE_KOK / "src"))

from veri_kumesi import etiketleri_oku, kalite_oku, sinif_adlari   # noqa: E402

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

ISLENMIS = PROJE_KOK / "data" / "processed"
RAPOR = PROJE_KOK / "reports"


def bolum_topla(bolum: str) -> dict:
    klasor = ISLENMIS / bolum
    dosyalar = sorted(klasor.glob("*.npy")) if klasor.exists() else []
    if not dosyalar:
        return {}

    try:
        etiketler = etiketleri_oku(bolum)
    except FileNotFoundError:
        etiketler = {}
    kalite = kalite_oku(bolum)

    kareler, siniflar, kisiler, el_oranlari = [], [], [], []
    for y in dosyalar:
        # mmap: 36 bin dosyanın tamamını belleğe almadan sadece şeklini oku
        try:
            kare = np.load(y, mmap_mode="r").shape[0]
        except Exception:
            continue
        kareler.append(kare)
        siniflar.append(etiketler.get(y.stem, -1))
        kisiler.append(y.stem.split("_")[0])
        if y.stem in kalite:
            el_oranlari.append(kalite[y.stem])

    return {"dosya": dosyalar, "kare": np.array(kareler),
            "sinif": np.array(siniflar), "kisi": kisiler,
            "el_orani": np.array(el_oranlari)}


def uzunluk_karari_sinamasi(kare: np.ndarray, hedef: int = 64) -> dict:
    """Seçilen dizi uzunluğu dağılıma uyuyor mu?"""
    kisa = int((kare < hedef).sum())
    uzun = int((kare > hedef).sum())
    tam = int((kare == hedef).sum())
    n = len(kare)

    # Uzun videolarda ne kadar "sıkıştırma" oluyor? 96 kare 48'e inerse
    # her iki kareden biri kadar bilgi ara değere gömülüyor.
    sikisma = kare[kare > hedef] / hedef if uzun else np.array([])
    gerilme = hedef / kare[kare < hedef] if kisa else np.array([])

    return {
        "hedef": hedef, "toplam": n,
        "kisa": kisa, "kisa_yuzde": round(kisa / n * 100, 1),
        "uzun": uzun, "uzun_yuzde": round(uzun / n * 100, 1),
        "tam": tam,
        "en_cok_sikisma": round(float(sikisma.max()), 2) if sikisma.size else 0.0,
        "ortalama_sikisma": round(float(sikisma.mean()), 2) if sikisma.size else 0.0,
        "en_cok_gerilme": round(float(gerilme.max()), 2) if gerilme.size else 0.0,
        "ortalama_gerilme": round(float(gerilme.mean()), 2) if gerilme.size else 0.0,
    }


def grafik_ciz(veri: dict, bolum: str, yol: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    kare = veri["kare"]
    fig, eksenler = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"AUTSL veri analizi — {bolum} bölümü "
                 f"({len(kare)} video)", fontsize=14)

    # 1) Kare sayısı dağılımı + seçtiğimiz uzunluk
    e = eksenler[0, 0]
    e.hist(kare, bins=40, color="#4C72B0", edgecolor="white")
    e.axvline(64, color="#C44E52", linestyle="--", linewidth=2,
              label="seçilen uzunluk (64)")
    e.axvline(float(np.median(kare)), color="#55A868", linestyle=":",
              linewidth=2, label=f"ortanca ({np.median(kare):.0f})")
    e.set_xlabel("video başına kare sayısı")
    e.set_ylabel("video adedi")
    e.set_title("Dizi uzunluğu dağılımı")
    e.legend(fontsize=9)

    # 2) El bulunma oranı dağılımı
    e = eksenler[0, 1]
    if veri["el_orani"].size:
        e.hist(veri["el_orani"] * 100, bins=40, color="#DD8452",
               edgecolor="white")
        e.axvline(50, color="#C44E52", linestyle="--",
                  label="ayıklama eşiği önerisi (%50)")
        e.set_xlabel("en az bir el bulunan kare oranı (%)")
        e.set_ylabel("video adedi")
        e.set_title("El tespit kalitesi")
        e.legend(fontsize=9)
    else:
        e.text(0.5, 0.5, "kalite ölçümü yok", ha="center", va="center")
        e.set_axis_off()

    # 3) Kişi bazında el tespit oranı
    e = eksenler[1, 0]
    kisi_kalite = defaultdict(list)
    if veri["el_orani"].size:
        kalite = kalite_oku(bolum)
        for y in veri["dosya"]:
            if y.stem in kalite:
                kisi_kalite[y.stem.split("_")[0]].append(kalite[y.stem])
    if kisi_kalite:
        adlar = sorted(kisi_kalite, key=lambda k: np.mean(kisi_kalite[k]))
        ortalama = [np.mean(kisi_kalite[k]) * 100 for k in adlar]
        e.barh(adlar, ortalama, color="#64B5CD")
        e.set_xlabel("ortalama el tespit oranı (%)")
        e.set_title("Kişi bazında tespit kalitesi")
        e.set_xlim(0, 100)
        for i, v in enumerate(ortalama):
            e.text(v + 1, i, f"{v:.0f}", va="center", fontsize=8)
    else:
        e.text(0.5, 0.5, "kalite ölçümü yok", ha="center", va="center")
        e.set_axis_off()

    # 4) Sınıf dengesi
    e = eksenler[1, 1]
    gecerli = veri["sinif"][veri["sinif"] >= 0]
    if gecerli.size:
        sayim = Counter(gecerli.tolist())
        adet = np.array(sorted(sayim.values()))
        e.plot(adet, color="#8172B3", linewidth=2)
        e.fill_between(range(len(adet)), adet, alpha=0.3, color="#8172B3")
        e.set_xlabel("sınıflar (örnek sayısına göre sıralı)")
        e.set_ylabel("örnek adedi")
        e.set_title(f"Sınıf dengesi — {len(sayim)} sınıf, "
                    f"en az {adet.min()}, en çok {adet.max()}")
    else:
        e.text(0.5, 0.5, "etiket yok", ha="center", va="center")
        e.set_axis_off()

    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


def bolum_analiz(bolum: str) -> dict | None:
    veri = bolum_topla(bolum)
    if not veri:
        print(f"[atla] {bolum}: işlenmiş veri yok.")
        return None

    RAPOR.mkdir(parents=True, exist_ok=True)
    kare = veri["kare"]
    print("=" * 68)
    print(f"BÖLÜM: {bolum}  ({len(kare)} video)")
    print("=" * 68)

    print(f"  kare sayısı : ortalama {kare.mean():.1f}  ortanca {np.median(kare):.0f}  "
          f"en az {kare.min()}  en çok {kare.max()}")
    print(f"                yüzde 5: {np.percentile(kare,5):.0f}  "
          f"yüzde 95: {np.percentile(kare,95):.0f}")
    sure = kare / 30.0
    print(f"  süre (30 FPS): ortalama {sure.mean():.2f} sn  "
          f"en uzun {sure.max():.2f} sn")

    karar = uzunluk_karari_sinamasi(kare, 64)
    print(f"\n  SEÇTİĞİMİZ 64 KARE UZUNLUĞU DAĞILIMA UYUYOR MU?")
    print(f"    64'ten kısa : {karar['kisa']:>5} video (%{karar['kisa_yuzde']}) "
          f"-> ara değerle uzatılıyor, ortalama {karar['ortalama_gerilme']}x")
    print(f"    64'ten uzun : {karar['uzun']:>5} video (%{karar['uzun_yuzde']}) "
          f"-> sıkıştırılıyor, ortalama {karar['ortalama_sikisma']}x, "
          f"en çok {karar['en_cok_sikisma']}x")
    if karar["en_cok_sikisma"] > 2.0:
        print(f"    [dikkat] En uzun video {karar['en_cok_sikisma']}x sıkışıyor; "
              f"hızlı parmak hareketi kaybolabilir.")
    else:
        print(f"    [iyi] En kötü durumda bile sıkışma {karar['en_cok_sikisma']}x, "
              f"yani zamansal ayrıntı büyük ölçüde korunuyor.")

    if veri["el_orani"].size:
        el = veri["el_orani"]
        print(f"\n  el tespit oranı: ortalama %{el.mean()*100:.1f}  "
              f"ortanca %{np.median(el)*100:.1f}")
        for esik in (0.0, 0.25, 0.5):
            n = int((el <= esik).sum())
            print(f"    <= %{esik*100:>3.0f} olan video: {n:>5} (%{n/len(el)*100:.1f})")

    kisi_sayim = Counter(veri["kisi"])
    print(f"\n  kişi sayısı : {len(kisi_sayim)}")
    for k, v in sorted(kisi_sayim.items()):
        print(f"    {k:<12s} {v:>5} video")

    gecerli = veri["sinif"][veri["sinif"] >= 0]
    if gecerli.size:
        sayim = Counter(gecerli.tolist())
        adet = np.array(list(sayim.values()))
        adlar = sinif_adlari()
        print(f"\n  sınıf : {len(sayim)} farklı işaret, "
              f"örnek sayısı {adet.min()}–{adet.max()} "
              f"(ortalama {adet.mean():.1f})")
        enaz = sorted(sayim.items(), key=lambda x: x[1])[:3]
        print("    en az örnekli: " + ", ".join(
            f"{adlar.get(s,('?',''))[0]} ({n})" for s, n in enaz))

    yol_png = RAPOR / f"veri_analizi_{bolum}.png"
    grafik_ciz(veri, bolum, yol_png)

    ozet = {
        "bolum": bolum, "video": int(len(kare)),
        "kare_ortalama": round(float(kare.mean()), 1),
        "kare_ortanca": int(np.median(kare)),
        "kare_en_az": int(kare.min()), "kare_en_cok": int(kare.max()),
        "uzunluk_karari": karar,
        "kisi": {k: int(v) for k, v in sorted(kisi_sayim.items())},
        "sinif_sayisi": int(len(set(gecerli.tolist()))) if gecerli.size else 0,
        "el_orani_ortalama": round(float(veri["el_orani"].mean()), 4)
        if veri["el_orani"].size else None,
    }
    (RAPOR / f"veri_analizi_{bolum}.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  yazıldı: {yol_png.name}, veri_analizi_{bolum}.json")
    return ozet


def main() -> None:
    c = argparse.ArgumentParser(description="AUTSL veri analizi")
    c.add_argument("--bolum", default="val",
                   choices=["train", "val", "test", "hepsi"])
    arg = c.parse_args()
    bolumler = ["train", "val", "test"] if arg.bolum == "hepsi" else [arg.bolum]
    for b in bolumler:
        bolum_analiz(b)
        print()


if __name__ == "__main__":
    main()
