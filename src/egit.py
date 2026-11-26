"""
Model eğitimi
=============

Kullanım
--------
  # Boru hattının uçtan uca çalıştığını hızlıca gör (2 devir, az yığın)
  .venv\\Scripts\\python src\\egit.py --model lstm --deneme

  # train henüz hazır değilken: val'i KİŞİYE GÖRE bölüp gerçek eğitim
  .venv\\Scripts\\python src\\egit.py --model lstm --kisi-ayir --sinif-sayisi 50

  # Normal eğitim (train -> val)
  .venv\\Scripts\\python src\\egit.py --model lstm --sinif-sayisi 50 --devir 40
  .venv\\Scripts\\python src\\egit.py --model transformer --sinif-sayisi 50

Neden "kişiye göre bölme" diye ayrı bir mod var?
------------------------------------------------
Nokta çıkarma 14 saat sürüyor ve train bölümü en sona kalıyor. O bitmeden
eğitimi denemek istiyoruz. Akla gelen ilk yol val'i rastgele ikiye bölmek -
ama bu YANLIŞ olurdu: aynı kişinin videoları hem eğitime hem doğrulamaya
düşer, model kişiyi tanıyarak skor alır ve gerçekte olmayan bir başarı
görürüz. Projenin bütün iddiası kişi bağımsız tanıma olduğu için bu hata
sonucu baştan geçersiz kılar.

Bu yüzden `--kisi-ayir` bölmeyi KİŞİ bazında yapıyor: bir kişinin bütün
videoları ya eğitimde ya doğrulamada, ikisinde birden asla değil.

Kaydedilenler
-------------
  models/{model}_{N}sinif_en_iyi.pt   : en iyi doğrulama skorunu veren model
  reports/{model}_{N}sinif_gecmis.csv : her devrin kayıp ve doğruluk değerleri

Checkpoint içinde ağırlıkların yanında model yapılandırması ve sınıf eşlemesi
de duruyor; böylece dosyayı yükleyen kod modelin nasıl kurulduğunu bilmek
zorunda kalmıyor ve tahmin edilen numarayı Türkçe kelimeye çevirebiliyor.

Eksik olan: veri artırma
------------------------
CLAUDE.md'de veri artırma (döndürme, ölçekleme, hız değiştirme, aynalama)
planlanıyor. Bu dosyada YOK; veri kümesi tarafına eklenecek. Şu anki eğitim
sonuçları bu yüzden artırma öncesi referans değerlerdir.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch                                               # noqa: E402
import torch.nn as nn                                      # noqa: E402
from torch.utils.data import DataLoader, Subset            # noqa: E402

from artirma import Artirici                                        # noqa: E402
from modeller import ONERILEN_LR, model_olustur, parametre_sayisi   # noqa: E402
from veri_kumesi import AutslVeriKumesi, sinif_adlari                # noqa: E402

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

PROJE_KOK = Path(__file__).resolve().parent.parent
MODEL_KLASOR = PROJE_KOK / "models"
RAPOR_KLASOR = PROJE_KOK / "reports"


# --------------------------------------------------------------- yardımcılar

def sinif_listesi_oku(ad: str) -> list[int]:
    """data/labels/{ad}_seti.csv dosyasindaki AUTSL sinif numaralarini okur.

    Neden ayri dosya: kelime secimi bir tasarim karari (hangi kelime neden
    secildi, hangi kategoride). Kodun icine gomulu bir liste yerine okunabilir
    bir tablo olarak duruyor; tezde dogrudan tablo olarak kullanilabilir.
    """
    import csv
    yol = PROJE_KOK / "data" / "labels" / f"{ad}_seti.csv"
    if not yol.exists():
        sys.exit(f"[hata] kelime listesi yok: {yol}")
    with yol.open(encoding="utf-8") as f:
        return sorted(int(r["ClassId"]) for r in csv.DictReader(f))


def tohum_ek(tohum: int = 42) -> None:
    """Tekrar üretilebilirlik: aynı tohumla aynı sonuç.

    Jüriye "bu sayıyı tekrar üretebilir misin?" sorusunun cevabı bu.
    """
    random.seed(tohum)
    np.random.seed(tohum)
    torch.manual_seed(tohum)
    torch.cuda.manual_seed_all(tohum)


def kisiye_gore_ayir(veri: AutslVeriKumesi, dogrulama_orani: float = 0.25,
                     tohum: int = 42) -> tuple[Subset, Subset, list, list]:
    """Veri kümesini KİŞİ bazında, örnek sayısına duyarlı şekilde ikiye böler.

    İki kural birlikte sağlanıyor:

    1. KİŞİ BAĞIMSIZLIĞI: bir kişinin bütün videoları ya eğitimde ya
       doğrulamada. Rastgele bölme bunu yok eder, model kişiyi tanıyarak skor
       alır ve gerçekte olmayan bir başarı görürüz.

    2. DENGELİ BOYUT: kişi başına örnek sayısı çok dengesiz olabiliyor (bu
       veride signer11'de 669, signer1'de 60 video). İlk sürüm "rastgele iki
       kişi seç" diyordu ve doğrulama kümesi eğitimden BÜYÜK çıktı (97'ye 83).
       Artık kişi kümeleri arasından, doğrulama payı hedefe en yakın olan
       seçiliyor.

    Kişi sayısı azsa (<=16) bütün olasılıklar denenir; çoksa açgözlü yöntem
    kullanılır (train bölümünde 31 kişi var, 2^31 kombinasyon denenemez).
    """
    sayim: dict[str, int] = {}
    for yol, _ in veri.ornekler:
        k = yol.stem.split("_")[0]
        sayim[k] = sayim.get(k, 0) + 1

    kisiler = sorted(sayim)
    if len(kisiler) < 2:
        raise ValueError(
            f"Bölme için en az 2 kişi gerekli, elde {len(kisiler)} var: "
            f"{kisiler}. Nokta çıkarma ilerleyince daha fazla kişi gelecek.")

    toplam = sum(sayim.values())
    hedef = toplam * dogrulama_orani

    def uygun(secim: tuple[str, ...]) -> bool:
        """Her iki taraf da boş olmamalı."""
        return 0 < len(secim) < len(kisiler)

    if len(kisiler) <= 16:
        from itertools import combinations
        adaylar = [s for r in range(1, len(kisiler))
                   for s in combinations(kisiler, r)]
        en_iyi = min((s for s in adaylar if uygun(s)),
                     key=lambda s: abs(sum(sayim[k] for k in s) - hedef))
        dogrulama_kumesi = set(en_iyi)
    else:
        # Açgözlü: büyükten küçüğe, hedefi aşmadıkça ekle
        rastgele = random.Random(tohum)
        sirali = sorted(kisiler, key=lambda k: -sayim[k])
        rastgele.shuffle(sirali[:0])              # sıralamayı koru, tohum kayıt için
        dogrulama_kumesi, biriken = set(), 0
        for k in sirali:
            if biriken + sayim[k] <= hedef or not dogrulama_kumesi:
                dogrulama_kumesi.add(k)
                biriken += sayim[k]
        if len(dogrulama_kumesi) == len(kisiler):      # hepsi gitmesin
            dogrulama_kumesi.discard(sirali[0])

    egitim_ind, dogrulama_ind = [], []
    for i, (yol, _) in enumerate(veri.ornekler):
        kisi = yol.stem.split("_")[0]
        (dogrulama_ind if kisi in dogrulama_kumesi else egitim_ind).append(i)

    egitim_kisiler = [k for k in kisiler if k not in dogrulama_kumesi]
    return (Subset(veri, egitim_ind), Subset(veri, dogrulama_ind),
            egitim_kisiler, sorted(dogrulama_kumesi))


def ilk_k_dogruluk(cikti: torch.Tensor, etiket: torch.Tensor,
                   k: int = 5) -> float:
    """İlk k tahmin içinde doğru sınıf var mı? (top-k doğruluk)

    CLAUDE.md değerlendirme ölçütleri arasında top-5 var. Mantığı şu: 226
    sınıflı bir işte modelin ilk tahmini yanlış olsa bile doğruyu ilk beşe
    koyması işe yarar bilgidir - gerçek zamanlı uygulamada kullanıcıya birkaç
    aday gösterilebilir.
    """
    k = min(k, cikti.shape[1])
    ilk_k = cikti.topk(k, dim=1).indices
    return (ilk_k == etiket.unsqueeze(1)).any(dim=1).float().mean().item()


def yigini_coz(yigin, cihaz):
    """Veri kümesi maske döndürüyorsa onu da ayır."""
    if len(yigin) == 3:
        x, y, maske = yigin
        return x.to(cihaz), y.to(cihaz), maske.to(cihaz)
    x, y = yigin
    return x.to(cihaz), y.to(cihaz), None


# --------------------------------------------------------------- devir işlemleri

def bir_devir_egit(model, yukleyici, kayip_fn, iyilestirici, cihaz,
                   en_fazla_yigin: int | None = None) -> dict:
    model.train()
    toplam_kayip = toplam = dogru = 0
    t0 = time.perf_counter()

    for i, yigin in enumerate(yukleyici):
        if en_fazla_yigin and i >= en_fazla_yigin:
            break
        x, y, maske = yigini_coz(yigin, cihaz)

        iyilestirici.zero_grad()
        cikti = model(x, maske)
        kayip = kayip_fn(cikti, y)
        kayip.backward()
        # Gradyan kırpma: Transformer ve LSTM'de ani gradyan sıçramaları
        # eğitimi bozabiliyor (ölçümde lr=3e-3'te Transformer ıraksamıştı).
        # Kırpma bu riski ucuz bir şekilde azaltıyor.
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        iyilestirici.step()

        toplam_kayip += kayip.item() * y.size(0)
        dogru += (cikti.argmax(1) == y).sum().item()
        toplam += y.size(0)

    return {"kayip": toplam_kayip / max(toplam, 1),
            "dogruluk": dogru / max(toplam, 1),
            "sure": time.perf_counter() - t0,
            "ornek": toplam}


@torch.no_grad()
def degerlendir(model, yukleyici, kayip_fn, cihaz,
                en_fazla_yigin: int | None = None) -> dict:
    model.eval()
    toplam_kayip = toplam = dogru = 0
    ilk5_toplam = 0.0
    ilk5_yigin = 0

    for i, yigin in enumerate(yukleyici):
        if en_fazla_yigin and i >= en_fazla_yigin:
            break
        x, y, maske = yigini_coz(yigin, cihaz)
        cikti = model(x, maske)
        toplam_kayip += kayip_fn(cikti, y).item() * y.size(0)
        dogru += (cikti.argmax(1) == y).sum().item()
        ilk5_toplam += ilk_k_dogruluk(cikti, y, 5) * y.size(0)
        ilk5_yigin += y.size(0)
        toplam += y.size(0)

    return {"kayip": toplam_kayip / max(toplam, 1),
            "dogruluk": dogru / max(toplam, 1),
            "ilk5": ilk5_toplam / max(ilk5_yigin, 1),
            "ornek": toplam}


# --------------------------------------------------------------- ana eğitim

def egit(arg) -> dict:
    tohum_ek(arg.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    MODEL_KLASOR.mkdir(parents=True, exist_ok=True)
    RAPOR_KLASOR.mkdir(parents=True, exist_ok=True)

    # ---------------- veri
    ortak = dict(uzunluk=arg.uzunluk,
                 uzunluk_yontemi=arg.uzunluk_yontemi,
                 sinif_sayisi=arg.sinif_sayisi,
                 en_az_el_orani=arg.en_az_el_orani,
                 paket=getattr(arg, "paket", False),
                 # Colab: paketi Drive'dan her devirde parca parca okumak yavas;
                 # RAM yeterliyse (Colab ~12 GB) bastan bellege al.
                 paket_bellege_al=getattr(arg, "paket_bellege_al", False))

    # Konu odakli kelime listesi (ornek: hastane seti). "Ilk N sinif" yerine
    # data/labels/{ad}_seti.csv dosyasindaki AUTSL numaralari kullanilir.
    liste_adi = getattr(arg, "sinif_listesi", None)
    if liste_adi:
        ortak["siniflar"] = sinif_listesi_oku(liste_adi)
        ortak.pop("sinif_sayisi", None)
        print(f"[veri] kelime listesi '{liste_adi}': "
              f"{len(ortak['siniflar'])} kelime")

    artirici = Artirici(tohum=arg.tohum) if arg.artirma else None

    if arg.kisi_ayir:
        # DIKKAT: Subset altindaki veri kumesi nesnesi PAYLASILIR. Tek nesne
        # uzerinden bolersek artirma dogrulamaya da sizar ve olcum bozulur.
        # Bu yuzden ayni bolum iki AYRI nesne olarak aciliyor: biri artirmali
        # (egitim), biri artirmasiz (dogrulama). Indeksler ayni siralamadan
        # geldigi icin kisi ayrimi bozulmuyor.
        tam_egitim = AutslVeriKumesi(arg.bolum, artirici=artirici, **ortak)
        tam_dogrulama = AutslVeriKumesi(arg.bolum, artirici=None, **ortak)
        tam = tam_egitim
        e_alt, d_alt, e_kisi, d_kisi = kisiye_gore_ayir(
            tam_egitim, arg.dogrulama_orani, arg.tohum)
        egitim = e_alt
        dogrulama = Subset(tam_dogrulama, d_alt.indices)
        sinif_adedi = tam.sinif_adedi
        oznitelik = tam.oznitelik_boyutu
        sinif_eslem = tam.ters_eslem
        print(f"[veri] '{arg.bolum}' bölümü KİŞİYE GÖRE ayrıldı")
        _t = len(egitim) + len(dogrulama)
        print(f"       eğitim kişileri    : {e_kisi}  "
              f"({len(egitim)} örnek, %{len(egitim)/_t*100:.0f})")
        print(f"       doğrulama kişileri : {d_kisi}  "
              f"({len(dogrulama)} örnek, %{len(dogrulama)/_t*100:.0f})")
        print("       (rastgele bölme kişi bağımsızlığını bozardı)")
    else:
        egitim_tam = AutslVeriKumesi("train", artirici=artirici, **ortak)
        dogrulama_tam = AutslVeriKumesi("val", artirici=None, **ortak)
        # Sınıf eşlemeleri aynı olmak ZORUNDA, yoksa etiketler kayar
        if egitim_tam.sinif_eslem != dogrulama_tam.sinif_eslem:
            ortak_siniflar = sorted(set(egitim_tam.sinif_eslem) &
                                    set(dogrulama_tam.sinif_eslem))
            print(f"[uyarı] eğitim ve doğrulama sınıf kümeleri farklı; "
                  f"{len(ortak_siniflar)} ortak sınıfla devam ediliyor")
            ortak["siniflar"] = ortak_siniflar
            ortak.pop("sinif_sayisi", None)
            egitim_tam = AutslVeriKumesi("train", artirici=artirici, **ortak)
            dogrulama_tam = AutslVeriKumesi("val", artirici=None, **ortak)
        egitim, dogrulama = egitim_tam, dogrulama_tam
        sinif_adedi = egitim_tam.sinif_adedi
        oznitelik = egitim_tam.oznitelik_boyutu
        sinif_eslem = egitim_tam.ters_eslem
        print(f"[veri] eğitim {len(egitim)} örnek, doğrulama {len(dogrulama)} örnek")

    if not len(egitim) or not len(dogrulama):
        sys.exit("[hata] Eğitim ya da doğrulama kümesi boş.")

    e_yukleyici = DataLoader(egitim, batch_size=arg.yigin, shuffle=True,
                             num_workers=arg.isci, drop_last=False)
    d_yukleyici = DataLoader(dogrulama, batch_size=arg.yigin, shuffle=False,
                             num_workers=arg.isci, drop_last=False)

    # ---------------- model
    lr = arg.lr if arg.lr is not None else ONERILEN_LR[arg.model]
    model = model_olustur(arg.model, oznitelik=oznitelik, sinif=sinif_adedi,
                          dropout=arg.dropout).to(cihaz)
    kayip_fn = nn.CrossEntropyLoss(label_smoothing=arg.etiket_yumusatma)
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=lr,
                                     weight_decay=arg.agirlik_cezasi)
    planlayici = torch.optim.lr_scheduler.ReduceLROnPlateau(
        iyilestirici, mode="max", factor=0.5, patience=max(2, arg.sabir // 3))

    print(f"[artırma] {artirici.ozet() if artirici else 'kapalı'}")
    print(f"[model] {arg.model}  {parametre_sayisi(model):,} parametre")
    print(f"        öznitelik {oznitelik}, sınıf {sinif_adedi}, cihaz {cihaz}")
    print(f"        lr {lr:.0e} (mimariye göre ölçülmüş değer), "
          f"dropout {arg.dropout}, etiket yumuşatma {arg.etiket_yumusatma}")

    # ---------------- döngü
    # Artirmasiz deneme ayri adla kaydedilmeli; yoksa artirmali en iyi modelin
    # (ve gecmisinin) uzerine yazar.
    etiket_eki = (f"{arg.model}_{sinif_adedi}sinif"
                  + (f"_{liste_adi}" if liste_adi else "")
                  + ("_kisiayir" if arg.kisi_ayir else "")
                  + ("" if arg.artirma else "_artirmasiz"))
    gecmis_yol = RAPOR_KLASOR / f"{etiket_eki}_gecmis.csv"
    model_yol = MODEL_KLASOR / f"{etiket_eki}_en_iyi.pt"

    en_iyi = -1.0
    en_iyi_devir = -1
    sabirsizlik = 0
    gecmis = []
    e_sinir = arg.deneme_yigin if arg.deneme else None
    devir_sayisi = 2 if arg.deneme else arg.devir

    print(f"\n{'devir':>5s} {'e.kayıp':>8s} {'e.doğr':>7s} "
          f"{'d.kayıp':>8s} {'d.doğr':>7s} {'d.ilk5':>7s} {'süre':>6s}  not")
    print("-" * 72)

    for devir in range(1, devir_sayisi + 1):
        e = bir_devir_egit(model, e_yukleyici, kayip_fn, iyilestirici, cihaz,
                           en_fazla_yigin=e_sinir)
        d = degerlendir(model, d_yukleyici, kayip_fn, cihaz,
                        en_fazla_yigin=e_sinir)
        planlayici.step(d["dogruluk"])

        not_ = ""
        if d["dogruluk"] > en_iyi:
            en_iyi = d["dogruluk"]
            en_iyi_devir = devir
            sabirsizlik = 0
            not_ = "en iyi -> kaydedildi"
            torch.save({
                "model_adi": arg.model,
                "durum": model.state_dict(),
                "oznitelik": oznitelik,
                "sinif_adedi": sinif_adedi,
                "sinif_eslem": sinif_eslem,      # 0..N-1 -> gerçek AUTSL numarası
                "sinif_listesi": liste_adi,
                "uzunluk": arg.uzunluk,
                "uzunluk_yontemi": arg.uzunluk_yontemi,
                "dropout": arg.dropout,
                "devir": devir,
                "dogrulama_dogrulugu": d["dogruluk"],
                "dogrulama_ilk5": d["ilk5"],
            }, model_yol)
        else:
            sabirsizlik += 1
            if sabirsizlik >= arg.sabir:
                not_ = f"erken durdurma ({arg.sabir} devir iyileşme yok)"

        print(f"{devir:>5d} {e['kayip']:>8.4f} {e['dogruluk']*100:>6.1f}% "
              f"{d['kayip']:>8.4f} {d['dogruluk']*100:>6.1f}% "
              f"{d['ilk5']*100:>6.1f}% {e['sure']:>5.0f}s  {not_}")

        gecmis.append({"devir": devir,
                       "egitim_kayip": round(e["kayip"], 5),
                       "egitim_dogruluk": round(e["dogruluk"], 5),
                       "dogrulama_kayip": round(d["kayip"], 5),
                       "dogrulama_dogruluk": round(d["dogruluk"], 5),
                       "dogrulama_ilk5": round(d["ilk5"], 5),
                       "lr": iyilestirici.param_groups[0]["lr"],
                       "sure_sn": round(e["sure"], 1)})

        with gecmis_yol.open("w", newline="", encoding="utf-8") as f:
            yazici = csv.DictWriter(f, fieldnames=list(gecmis[0].keys()))
            yazici.writeheader()
            yazici.writerows(gecmis)

        if sabirsizlik >= arg.sabir:
            break

    print("-" * 72)
    print(f"En iyi doğrulama doğruluğu: %{en_iyi*100:.2f} (devir {en_iyi_devir})")
    print(f"Model : {model_yol}")
    print(f"Geçmiş: {gecmis_yol}")

    # Referans: rastgele tahmin ne verir? Skoru yorumlamak için şart.
    print(f"\nKarşılaştırma için: rastgele tahmin %{100/sinif_adedi:.2f}, "
          f"en iyi modelimiz %{en_iyi*100:.2f} "
          f"({en_iyi*sinif_adedi:.0f} kat daha iyi)")

    return {"en_iyi": en_iyi, "devir": en_iyi_devir, "model_yol": str(model_yol)}


def sizinti_testi(bolum: str = "val", sinif_sayisi: int = 20,
                  paket: bool = False) -> bool:
    """Artırmanın doğrulama kümesine SIZMADIĞINI kanıtlar.

    Niye kalıcı bir sınama: `Subset` alttaki veri kümesi nesnesini PAYLAŞIR.
    Tek nesne üzerinden bölüp ona artırıcı verirsek artırma doğrulamaya da
    uygulanır; ölçüm her değerlendirmede farklı veri gördüğü için gürültülü
    ve karşılaştırılamaz olur. Hata sessizdir: program çalışır, sayı üretir,
    sadece sayı yanlıştır. Bütün tez sonuçlarını geçersiz kılabilecek türden
    bir hata olduğu için sınaması kodda duruyor.
    """
    from artirma import Artirici as _A
    print("=" * 66)
    print("SIZINTI SINAMASI: artırma doğrulamaya karışıyor mu?")
    print("=" * 66)
    ortak = dict(uzunluk=64, sinif_sayisi=sinif_sayisi,
                 paket=paket, torch_dondur=False)
    try:
        te = AutslVeriKumesi(bolum, artirici=_A(tohum=42), **ortak)
        td = AutslVeriKumesi(bolum, artirici=None, **ortak)
    except FileNotFoundError as hata:
        print(f"  [atla] {hata}")
        return True

    e_alt, d_alt, e_kisi, d_kisi = kisiye_gore_ayir(te, 0.25, 42)
    egitim, dogrulama = e_alt, Subset(td, d_alt.indices)
    sonuc = []

    x1, _ = dogrulama[0]
    x2, _ = dogrulama[0]
    k = bool(np.allclose(x1, x2))
    print(f"  [{'TAMAM' if k else 'HATA'}] doğrulama tekrar okumada "
          f"DEĞİŞMİYOR (fark {np.abs(x1 - x2).max():.1e})")
    sonuc.append(k)

    y1, _ = egitim[0]
    y2, _ = egitim[0]
    k = not np.allclose(y1, y2)
    print(f"  [{'TAMAM' if k else 'HATA'}] eğitim tekrar okumada DEĞİŞİYOR "
          f"(artırma gerçekten çalışıyor, fark {np.abs(y1 - y2).max():.2f})")
    sonuc.append(k)

    ek = {te.ornekler[i][0].stem.split("_")[0] for i in e_alt.indices}
    dk = {td.ornekler[i][0].stem.split("_")[0] for i in d_alt.indices}
    k = not (ek & dk)
    print(f"  [{'TAMAM' if k else 'HATA'}] kişi çakışması yok "
          f"(eğitim {sorted(ek)}, doğrulama {sorted(dk)})")
    sonuc.append(k)

    kayma = [i for i in d_alt.indices if te.ornekler[i][0] != td.ornekler[i][0]]
    k = not kayma
    print(f"  [{'TAMAM' if k else 'HATA'}] iki nesnede indeksler aynı dosyayı "
          f"gösteriyor ({len(kayma)} kayma)")
    sonuc.append(k)

    print("-" * 66)
    hepsi = all(sonuc)
    print("SONUÇ: " + ("sızıntı yok." if hepsi else "SIZINTI VAR, sonuçlar güvenilmez."))
    return hepsi


def main() -> None:
    c = argparse.ArgumentParser(description="İşaret tanıma modeli eğitimi")
    c.add_argument("--model", default="lstm",
                   choices=["lstm", "gru", "transformer"])
    c.add_argument("--bolum", default="val",
                   help="--kisi-ayir ile kullanılacak bölüm")
    c.add_argument("--kisi-ayir", action="store_true",
                   help="Tek bölümü KİŞİYE GÖRE eğitim/doğrulama diye ayır "
                        "(train hazır olmadığında)")
    c.add_argument("--dogrulama-orani", type=float, default=0.25,
                   help="--kisi-ayir ile doğrulamaya ayrılacak örnek payı "
                        "(kişi kümeleri bu orana en yakın olacak şekilde seçilir)")
    c.add_argument("--sinif-sayisi", type=int, default=None,
                   help="Sadece ilk N sınıf (plandaki 50 kelimelik alt küme)")
    c.add_argument("--sinif-listesi", type=str, default=None,
                   help="Konu odakli kelime listesi: data/labels/{AD}_seti.csv "
                        "(ornek: hastane). --sinif-sayisi yerine kullanilir")
    c.add_argument("--devir", type=int, default=40)
    c.add_argument("--yigin", type=int, default=32)
    c.add_argument("--lr", type=float, default=None,
                   help="Verilmezse mimariye göre ölçülmüş değer kullanılır")
    c.add_argument("--dropout", type=float, default=0.3)
    c.add_argument("--agirlik-cezasi", type=float, default=1e-4)
    c.add_argument("--etiket-yumusatma", type=float, default=0.1,
                   help="Etiket yumuşatma: modelin aşırı kendinden emin "
                        "olmasını engeller, genellemeye yardım eder")
    c.add_argument("--sabir", type=int, default=8,
                   help="Kaç devir iyileşme olmazsa dursun")
    c.add_argument("--uzunluk", type=int, default=64)
    c.add_argument("--uzunluk-yontemi", default="yeniden_ornekle",
                   choices=["yeniden_ornekle", "doldur"])
    c.add_argument("--en-az-el-orani", type=float, default=0.0,
                   help="El bulunma oranı bu değerin altındaki videoları at")
    c.add_argument("--paket", action="store_true",
                   help="Tek tek .npy yerine paketten oku (Colab icin; "
                        "bellek eslemeli, RAM'e almaz)")
    c.add_argument("--artirma", action="store_true",
                   help="Veri artırmayı aç (YALNIZCA eğitim kümesine uygulanır)")
    c.add_argument("--isci", type=int, default=0)
    c.add_argument("--tohum", type=int, default=42)
    c.add_argument("--deneme", action="store_true",
                   help="Hızlı duman testi: 2 devir, az yığın")
    c.add_argument("--deneme-yigin", type=int, default=5)
    c.add_argument("--sizinti-testi", action="store_true",
                   help="Artırmanın doğrulamaya sızmadığını sına ve çık")
    arg = c.parse_args()

    if arg.sizinti_testi:
        sys.exit(0 if sizinti_testi(arg.bolum, arg.sinif_sayisi or 20,
                                    getattr(arg, 'paket', False)) else 1)

    egit(arg)


if __name__ == "__main__":
    main()
