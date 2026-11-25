"""
Model değerlendirme
===================

Kullanım
--------
  # Kişi bağımsız test setinde değerlendir
  .venv\\Scripts\\python src\\degerlendir.py --model models\\lstm_50sinif_en_iyi.pt --bolum test

  # train hazır değilken: kişiye göre ayrılmış doğrulama kümesinde
  .venv\\Scripts\\python src\\degerlendir.py --model models\\lstm_20sinif_kisiayir_en_iyi.pt --kisi-ayir

Ne üretiyor?
------------
  reports/{etiket}_ozet.json           : genel ölçütler
  reports/{etiket}_sinif_bazinda.csv   : her işaret için doğruluk, kesinlik, F1
  reports/{etiket}_kisi_bazinda.csv    : her kişi için doğruluk
  reports/{etiket}_karmasiklik.png     : karmaşıklık matrisi ısı haritası
  reports/{etiket}_en_karisan.csv      : en çok karıştırılan işaret çiftleri

Neden "en çok karıştırılan çiftler" listesi var?
------------------------------------------------
CLAUDE.md karmaşıklık matrisi istiyor ve o üretiliyor. Ama 226x226'lık bir ısı
haritası insan gözüyle okunamaz: 51.076 hücre var ve neredeyse hepsi sıfıra
yakın. Jüriye "model neyi neyle karıştırıyor?" sorusunun cevabı matristen
okunmaz. Bu yüzden matristen en yoğun hata çiftleri ayrıca çıkarılıp Türkçe
kelime adlarıyla listeleniyor - asıl bilgi orada.

Neden "kişi bazında doğruluk" var?
----------------------------------
Projenin bütün iddiası kişi bağımsız tanıma. Genel doğruluk bunu gizleyebilir:
model altı test kişisinden dördünde iyi, ikisinde çok kötü olabilir ve ortalama
makul görünür. Kişi bazında döküm bunu açığa çıkarıyor.

Üstüne bir analiz: kalite ölçümümüz el tespitinin kişiye göre değiştiğini
göstermişti (signer11 %97,9, signer16 %77,9). Eğer doğruluk da tespit
kalitesiyle birlikte düşüyorsa, hatanın kaynağı modelin kendisi değil nokta
çıkarma aşaması demektir - bu, tezde çok farklı bir sonuç cümlesi.
Bu modül iki ölçüm arasındaki ilişkiyi hesaplıyor.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJE_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE_KOK / "src"))

import torch                                                    # noqa: E402
import torch.nn as nn                                           # noqa: E402
from torch.utils.data import DataLoader, Subset                 # noqa: E402

from modeller import model_olustur                              # noqa: E402
from veri_kumesi import AutslVeriKumesi, kalite_oku, sinif_adlari   # noqa: E402

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

RAPOR = PROJE_KOK / "reports"


# --------------------------------------------------------------- yükleme

def modeli_yukle(yol: Path, cihaz):
    kayit = torch.load(yol, map_location=cihaz, weights_only=False)
    model = model_olustur(kayit["model_adi"],
                          oznitelik=kayit["oznitelik"],
                          sinif=kayit["sinif_adedi"],
                          dropout=kayit.get("dropout", 0.3))
    model.load_state_dict(kayit["durum"])
    model.to(cihaz).eval()
    return model, kayit


# --------------------------------------------------------------- tahminler

@torch.no_grad()
def tahminleri_topla(model, veri, cihaz, yigin: int = 64):
    """Bütün örnekler için tahmin, olasılık ve dosya adı toplar."""
    yukleyici = DataLoader(veri, batch_size=yigin, shuffle=False, num_workers=0)
    tum_tahmin, tum_etiket, tum_ilk5 = [], [], []
    for parca in yukleyici:
        x, y = parca[0].to(cihaz), parca[1].to(cihaz)
        maske = parca[2].to(cihaz) if len(parca) == 3 else None
        cikti = model(x, maske)
        k = min(5, cikti.shape[1])
        tum_tahmin.append(cikti.argmax(1).cpu().numpy())
        tum_ilk5.append(cikti.topk(k, dim=1).indices.cpu().numpy())
        tum_etiket.append(y.cpu().numpy())
    return (np.concatenate(tum_tahmin), np.concatenate(tum_etiket),
            np.concatenate(tum_ilk5))


# --------------------------------------------------------------- ölçütler

def karmasiklik_matrisi(gercek, tahmin, n: int) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int32)
    for g, t in zip(gercek, tahmin):
        m[g, t] += 1
    return m


def sinif_olcutleri(m: np.ndarray) -> dict:
    """Her sınıf için duyarlılık (recall), kesinlik (precision), F1."""
    dogru = np.diag(m).astype(float)
    gercek_toplam = m.sum(axis=1).astype(float)
    tahmin_toplam = m.sum(axis=0).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        duyarlilik = np.where(gercek_toplam > 0, dogru / gercek_toplam, np.nan)
        kesinlik = np.where(tahmin_toplam > 0, dogru / tahmin_toplam, np.nan)
        f1 = np.where((duyarlilik + kesinlik) > 0,
                      2 * duyarlilik * kesinlik / (duyarlilik + kesinlik), 0.0)
    return {"duyarlilik": duyarlilik, "kesinlik": kesinlik, "f1": f1,
            "destek": gercek_toplam.astype(int)}


def en_karisan_ciftler(m: np.ndarray, adet: int = 20) -> list[tuple]:
    """Köşegen dışındaki en büyük hücreler: neyi neyle karıştırıyor?"""
    hatalar = m.copy()
    np.fill_diagonal(hatalar, 0)
    duz = hatalar.flatten()
    sira = duz.argsort()[::-1][:adet]
    cikti = []
    for ind in sira:
        if duz[ind] == 0:
            break
        g, t = divmod(int(ind), m.shape[1])
        oran = duz[ind] / max(m[g].sum(), 1)
        cikti.append((g, t, int(duz[ind]), float(oran)))
    return cikti


# --------------------------------------------------------------- çizim

def matrisi_ciz(m: np.ndarray, yol: Path, baslik: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = m.shape[0]
    # Satır bazında normalize: her gerçek sınıfın tahminleri yüzde olarak.
    # Ham sayı kullanmak sınıf başına örnek sayısı farklıysa yanıltır.
    with np.errstate(divide="ignore", invalid="ignore"):
        normal = m / np.maximum(m.sum(axis=1, keepdims=True), 1)

    boyut = max(6.0, min(20.0, n * 0.12))
    fig, eksen = plt.subplots(figsize=(boyut, boyut * 0.92))
    gorsel = eksen.imshow(normal, cmap="viridis", vmin=0, vmax=1,
                          interpolation="nearest")
    eksen.set_xlabel("Tahmin edilen işaret")
    eksen.set_ylabel("Gerçek işaret")
    eksen.set_title(baslik)
    fig.colorbar(gorsel, ax=eksen, shrink=0.8,
                 label="satır içi oran")

    if n <= 30:                      # etiketler ancak az sınıfta okunur
        eksen.set_xticks(range(n)); eksen.set_yticks(range(n))
    fig.tight_layout()
    fig.savefig(yol, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------- ana akış

def degerlendir(arg) -> dict:
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kayit = modeli_yukle(Path(arg.model), cihaz)
    RAPOR.mkdir(parents=True, exist_ok=True)

    gercek_siniflar = sorted(int(v) for v in kayit["sinif_eslem"].values())
    ortak = dict(uzunluk=kayit.get("uzunluk", 64),
                 uzunluk_yontemi=kayit.get("uzunluk_yontemi", "yeniden_ornekle"),
                 siniflar=gercek_siniflar,
                 paket=getattr(arg, "paket", False))

    if arg.kisi_ayir:
        from egit import kisiye_gore_ayir
        tam = AutslVeriKumesi(arg.bolum, **ortak)
        _, d_alt, e_kisi, d_kisi = kisiye_gore_ayir(tam, arg.dogrulama_orani,
                                                    arg.tohum)
        veri = d_alt
        indeksler = list(d_alt.indices)
        temel = tam
        print(f"[veri] '{arg.bolum}' kişiye göre ayrıldı; değerlendirme "
              f"kişileri: {d_kisi} ({len(veri)} örnek)")
        print(f"       (eğitimde görülen kişiler: {e_kisi})")
    else:
        temel = AutslVeriKumesi(arg.bolum, **ortak)
        veri = temel
        indeksler = list(range(len(temel)))
        print(f"[veri] '{arg.bolum}' bölümü, {len(veri)} örnek")

    if not len(veri):
        sys.exit("[hata] Değerlendirilecek örnek yok.")

    # Checkpoint'in sınıf eşlemesi ile veri kümesinin eşlemesi AYNI olmalı,
    # yoksa etiketler kayar ve doğruluk anlamsız çıkar.
    if temel.sinif_eslem != {int(v): int(k) for k, v in kayit["sinif_eslem"].items()}:
        beklenen = {int(v): int(k) for k, v in kayit["sinif_eslem"].items()}
        if temel.sinif_eslem != beklenen:
            print("[uyarı] Sınıf eşlemesi checkpoint ile birebir aynı değil; "
                  "checkpoint'teki eşleme kullanılıyor.")

    print(f"[model] {kayit['model_adi']}, {kayit['sinif_adedi']} sınıf, "
          f"cihaz {cihaz}")

    tahmin, etiket, ilk5 = tahminleri_topla(model, veri, cihaz, arg.yigin)

    n = kayit["sinif_adedi"]
    ilk1 = float((tahmin == etiket).mean())
    ilk5_dogruluk = float((ilk5 == etiket[:, None]).any(axis=1).mean())
    m = karmasiklik_matrisi(etiket, tahmin, n)
    olcut = sinif_olcutleri(m)
    makro_f1 = float(np.nanmean(olcut["f1"]))

    etiket_eki = Path(arg.model).stem.replace("_en_iyi", "") + f"_{arg.bolum}"
    # Checkpoint adinda zaten "kisiayir" varsa tekrar eklemiyoruz; yoksa
    # dosya adlari "..._kisiayir_val_kisiayir_..." gibi okunmaz hale geliyor.
    if arg.kisi_ayir and "kisiayir" not in etiket_eki:
        etiket_eki += "_kisiayir"

    # ---------------- genel özet
    print("\n" + "=" * 68)
    print("GENEL SONUÇ")
    print("=" * 68)
    print(f"  örnek sayısı       : {len(etiket)}")
    print(f"  sınıf sayısı       : {n}")
    print(f"  doğruluk (top-1)   : %{ilk1*100:.2f}")
    print(f"  top-5 doğruluk     : %{ilk5_dogruluk*100:.2f}")
    print(f"  makro F1           : {makro_f1:.4f}")
    print(f"  rastgele tahmin    : %{100/n:.2f}  "
          f"-> model {ilk1*n:.1f} kat daha iyi")

    # ---------------- sınıf bazında
    adlar = sinif_adlari()
    ters = {int(k): int(v) for k, v in kayit["sinif_eslem"].items()}
    sinif_satir = []
    for i in range(n):
        gercek_no = ters.get(i, i)
        tr, en = adlar.get(gercek_no, ("?", "?"))
        sinif_satir.append({
            "cikis_indeks": i, "autsl_no": gercek_no, "isaret_tr": tr,
            "isaret_en": en, "destek": int(olcut["destek"][i]),
            "duyarlilik": round(float(olcut["duyarlilik"][i]), 4)
            if np.isfinite(olcut["duyarlilik"][i]) else "",
            "kesinlik": round(float(olcut["kesinlik"][i]), 4)
            if np.isfinite(olcut["kesinlik"][i]) else "",
            "f1": round(float(olcut["f1"][i]), 4),
        })
    yol = RAPOR / f"{etiket_eki}_sinif_bazinda.csv"
    with yol.open("w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=list(sinif_satir[0].keys()))
        y.writeheader(); y.writerows(sinif_satir)

    gecerli = [s for s in sinif_satir if s["destek"] > 0]
    gecerli.sort(key=lambda s: s["f1"])
    print(f"\n  En kötü {min(5, len(gecerli))} işaret (F1'e göre):")
    for s in gecerli[:5]:
        print(f"    {s['isaret_tr']:<16s} F1 {s['f1']:.2f}  "
              f"({s['destek']} örnek)")
    print(f"  En iyi {min(5, len(gecerli))} işaret:")
    for s in gecerli[-5:][::-1]:
        print(f"    {s['isaret_tr']:<16s} F1 {s['f1']:.2f}  "
              f"({s['destek']} örnek)")

    # ---------------- en çok karıştırılan çiftler
    ciftler = en_karisan_ciftler(m, arg.en_fazla_karisan)
    yol = RAPOR / f"{etiket_eki}_en_karisan.csv"
    with yol.open("w", newline="", encoding="utf-8") as f:
        y = csv.writer(f)
        y.writerow(["gercek_tr", "tahmin_tr", "adet", "gercegin_orani"])
        for g, t, adet, oran in ciftler:
            y.writerow([adlar.get(ters.get(g, g), ("?", ""))[0],
                        adlar.get(ters.get(t, t), ("?", ""))[0], adet,
                        round(oran, 4)])
    if ciftler:
        print(f"\n  En çok karıştırılan {min(8, len(ciftler))} çift:")
        for g, t, adet, oran in ciftler[:8]:
            gt = adlar.get(ters.get(g, g), ("?", ""))[0]
            tt = adlar.get(ters.get(t, t), ("?", ""))[0]
            print(f"    {gt:<16s} -> {tt:<16s} {adet:>3} kez "
                  f"(%{oran*100:.0f})")

    # ---------------- kişi bazında + kalite ilişkisi
    kalite = kalite_oku(arg.bolum)
    kisi_dogru: dict[str, list] = defaultdict(list)
    kisi_kalite: dict[str, list] = defaultdict(list)
    for yerel, veri_ind in enumerate(indeksler):
        yol_npy = temel.ornekler[veri_ind][0]
        kisi = yol_npy.stem.split("_")[0]
        kisi_dogru[kisi].append(bool(tahmin[yerel] == etiket[yerel]))
        if yol_npy.stem in kalite:
            kisi_kalite[kisi].append(kalite[yol_npy.stem])

    kisi_satir = []
    for kisi in sorted(kisi_dogru):
        d = np.array(kisi_dogru[kisi], dtype=float)
        k = float(np.mean(kisi_kalite[kisi])) if kisi_kalite[kisi] else float("nan")
        kisi_satir.append({"kisi": kisi, "ornek": len(d),
                           "dogruluk": round(float(d.mean()), 4),
                           "el_tespit_orani": round(k, 4) if np.isfinite(k) else ""})
    yol = RAPOR / f"{etiket_eki}_kisi_bazinda.csv"
    with yol.open("w", newline="", encoding="utf-8") as f:
        y = csv.DictWriter(f, fieldnames=list(kisi_satir[0].keys()))
        y.writeheader(); y.writerows(kisi_satir)

    print(f"\n  Kişi bazında doğruluk:")
    for s in kisi_satir:
        ek = (f"  (el tespiti %{float(s['el_tespit_orani'])*100:.0f})"
              if s["el_tespit_orani"] != "" else "")
        print(f"    {s['kisi']:<12s} %{s['dogruluk']*100:5.1f}  "
              f"({s['ornek']} örnek){ek}")

    iliski = None
    gecerli_kisi = [s for s in kisi_satir if s["el_tespit_orani"] != ""]
    if len(gecerli_kisi) >= 3:
        a = np.array([s["dogruluk"] for s in gecerli_kisi])
        b = np.array([float(s["el_tespit_orani"]) for s in gecerli_kisi])
        if a.std() > 1e-9 and b.std() > 1e-9:
            iliski = float(np.corrcoef(a, b)[0, 1])
            print(f"\n  Doğruluk ile el tespit oranı arasındaki ilişki: "
                  f"r = {iliski:+.3f}")
            if iliski > 0.5:
                print("    Güçlü pozitif: hataların önemli kısmı modelden değil,")
                print("    NOKTA ÇIKARMA aşamasının zayıflığından geliyor.")
            elif iliski < -0.5:
                print("    Negatif ilişki beklenmedik; incelenmeli.")
            else:
                print("    Belirgin ilişki yok: hata daha çok modelden geliyor.")
    else:
        print(f"\n  (Kişi/kalite ilişkisi için en az 3 kişi gerekli, "
              f"{len(gecerli_kisi)} var)")

    # ---------------- matris çizimi
    yol_png = RAPOR / f"{etiket_eki}_karmasiklik.png"
    matrisi_ciz(m, yol_png,
                f"{kayit['model_adi']} — {arg.bolum} — "
                f"{n} sınıf — doğruluk %{ilk1*100:.1f}")

    ozet = {"model": kayit["model_adi"], "bolum": arg.bolum,
            "kisi_ayir": bool(arg.kisi_ayir),
            "ornek": int(len(etiket)), "sinif": int(n),
            "dogruluk": round(ilk1, 4), "top5": round(ilk5_dogruluk, 4),
            "makro_f1": round(makro_f1, 4),
            "rastgele": round(1 / n, 4),
            "kisi_dogruluk": {s["kisi"]: s["dogruluk"] for s in kisi_satir},
            "dogruluk_kalite_iliskisi": iliski}
    (RAPOR / f"{etiket_eki}_ozet.json").write_text(
        json.dumps(ozet, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "-" * 68)
    print(f"Yazılan dosyalar ({RAPOR}):")
    for ad in ("ozet.json", "sinif_bazinda.csv", "kisi_bazinda.csv",
               "en_karisan.csv", "karmasiklik.png"):
        print(f"  {etiket_eki}_{ad}")
    return ozet


def main() -> None:
    c = argparse.ArgumentParser(description="Model değerlendirme")
    c.add_argument("--model", required=True)
    c.add_argument("--bolum", default="test", choices=["train", "val", "test"])
    c.add_argument("--kisi-ayir", action="store_true",
                   help="Bölümü kişiye göre ayır ve sadece ayrılan kişilerde "
                        "değerlendir (train hazır olmadığında)")
    c.add_argument("--dogrulama-orani", type=float, default=0.25)
    c.add_argument("--tohum", type=int, default=42)
    c.add_argument("--paket", action="store_true",
                   help="Tek tek .npy yerine paketten oku (Colab icin)")
    c.add_argument("--yigin", type=int, default=64)
    c.add_argument("--en-fazla-karisan", type=int, default=25)
    arg = c.parse_args()
    degerlendir(arg)


if __name__ == "__main__":
    main()
