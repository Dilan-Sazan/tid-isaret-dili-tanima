"""
Colab defteri için ortak kurulum
================================

Defterdeki her eğitim hücresi bu modülü kendisi içe aktarıyor. Böylece Colab
oturumu yeniden başladığında (sayfa yenileme, bağlantı kopması, boşta kalma)
önceki hücreleri sırayla çalıştırmak gerekmiyor; her hücre tek başına çalışır.

Bunun gerekçesi yaşandı: oturum iki kez yeniden başladı ve önceki hücrelerde
tanımlanan `calistir` ile `sys.path` ayarı kayboldu (NameError,
ModuleNotFoundError).

Sonuçlar da bellekteki değişkenlerden değil, Drive'daki `reports/*_gecmis.csv`
dosyalarından okunuyor (`sonuc_oku`): karşılaştırma hücresi, modeller farklı
oturumlarda eğitilmiş olsa bile çalışır.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

PROJE_KOK = Path(__file__).resolve().parent.parent
RAPOR = PROJE_KOK / "reports"


def calistir(model: str, sinif_sayisi: int | None = 50, devir: int = 40,
             artirma: bool = True, **ek) -> dict:
    """egit()'i defterin varsayılan ayarlarıyla çağırır."""
    from egit import egit

    arg = argparse.Namespace(
        model=model, bolum="val", kisi_ayir=False, dogrulama_orani=0.25,
        sinif_sayisi=sinif_sayisi, devir=devir, yigin=64, lr=None,
        dropout=0.3, agirlik_cezasi=1e-4, etiket_yumusatma=0.1,
        sabir=8, uzunluk=64, uzunluk_yontemi="yeniden_ornekle",
        en_az_el_orani=0.0, artirma=artirma, isci=2, tohum=42,
        deneme=False, deneme_yigin=5, paket=True,
        paket_bellege_al=True)
    for a, d in ek.items():
        setattr(arg, a, d)
    return egit(arg)


def sonuc_oku(etiket: str) -> dict | None:
    """reports/{etiket}_gecmis.csv'den en iyi doğrulama doğruluğunu okur.

    Örnek etiket: 'lstm_50sinif', 'gru_50sinif', 'lstm_50sinif_artirmasiz'.
    Dosya yoksa (model henüz eğitilmediyse) None döner.
    """
    yol = RAPOR / f"{etiket}_gecmis.csv"
    if not yol.exists():
        return None
    with yol.open(encoding="utf-8") as f:
        satirlar = list(csv.DictReader(f))
    if not satirlar:
        return None
    en_iyi = max(satirlar, key=lambda s: float(s["dogrulama_dogruluk"]))
    return {"en_iyi": float(en_iyi["dogrulama_dogruluk"]),
            "ilk5": float(en_iyi["dogrulama_ilk5"]),
            "devir": int(en_iyi["devir"]),
            "toplam_devir": len(satirlar)}
