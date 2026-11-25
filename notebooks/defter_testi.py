"""
Colab defterinin yapısal doğrulaması
====================================

Kullanım
--------
  .venv\\Scripts\\python notebooks\\defter_testi.py

Niye gerekli?
-------------
`notebooks/colab_egitim.ipynb` eğitim fonksiyonlarını komut satırından değil,
elle kurulmuş bir `argparse.Namespace` ile çağırıyor. Eksik ya da yanlış adlı
TEK bir alan Colab'da ilk eğitim hücresinde `AttributeError` verir — ve orada
hata ayıklamak (GPU kotası yanarken, Drive bağlıyken) yerelde ayıklamaktan çok
daha zahmetli.

Bu test defteri ÇALIŞTIRMADAN şunları doğruluyor:
  1. Defterin kurduğu Namespace, `egit()`in gövdesinde geçen bütün `arg.<alan>`
     isimlerini kapsıyor mu?
  2. Aynı şey `degerlendir()` için
  3. Defterin çağırdığı bütün isimler (sınıf, fonksiyon) modüllerde var mı?
  4. Kişi çakışması kontrolü defterde duruyor mu?

Alan isimleri koddan düzenli ifadeyle çıkarılıyor, elle yazılmış bir listeyle
karşılaştırılmıyor; yani `egit()`e yeni bir `arg.yeni_alan` eklenirse bu test
onu kendiliğinden yakalar.
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(KOK / "src"))

if sys.stdout is not None:
    sys.stdout.reconfigure(encoding="utf-8")

import degerlendir as deg_modulu     # noqa: E402
import egit as egit_modulu           # noqa: E402
import paketle                       # noqa: E402
import veri_kumesi                   # noqa: E402

DEFTER = KOK / "notebooks" / "colab_egitim.ipynb"


def kullanilan_alanlar(fonksiyon) -> set[str]:
    """Fonksiyon gövdesinde geçen bütün `arg.<alan>` isimleri."""
    kaynak = inspect.getsource(fonksiyon)
    alanlar = set(re.findall(r"\barg\.([a-zA-Z_][a-zA-Z0-9_]*)", kaynak))
    alanlar |= set(re.findall(
        r'getattr\(\s*arg\s*,\s*["\']([a-zA-Z_0-9]+)["\']', kaynak))
    return alanlar


def main() -> None:
    if not DEFTER.exists():
        sys.exit(f"[hata] defter yok: {DEFTER}")

    nb = json.loads(DEFTER.read_text(encoding="utf-8"))
    hucreler = ["".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code"]

    print("=" * 70)
    print("COLAB DEFTERİ YAPISAL DOĞRULAMASI")
    print("=" * 70)
    print(f"  defter: {DEFTER.name}  ({len(nb['cells'])} hücre, "
          f"{len(hucreler)} kod hücresi)")

    sonuc: list[bool] = []

    def bildir(ad: str, tamam: bool, ek: str = "") -> None:
        print(f"  [{'TAMAM' if tamam else 'HATA'}] {ad}" + (f"  {ek}" if ek else ""))
        sonuc.append(tamam)

    # --- Kod hücrelerinin söz dizimi
    hatali = []
    for i, k in enumerate(hucreler):
        try:
            compile(k, f"<hucre {i}>", "exec")
        except SyntaxError as hata:
            hatali.append((i, hata))
    bildir("bütün kod hücrelerinin söz dizimi geçerli", not hatali,
           f"{len(hatali)} hatalı" if hatali else f"{len(hucreler)} hücre")

    # --- egit() çağrısı
    # calistir() artık src/colab_kurulum.py içinde; hücreler onu içe aktarıyor.
    # (Colab oturumu yeniden başlayınca defterde tanımlı fonksiyon kayboluyordu.)
    egitim_hucreleri = [k for k in hucreler if "calistir(" in k
                        and "def calistir(" not in k]
    hepsi_aktariyor = all("from colab_kurulum import" in k
                          for k in egitim_hucreleri)
    bildir("her eğitim hücresi kurulumu kendisi yapıyor (tek başına çalışır)",
           bool(egitim_hucreleri) and hepsi_aktariyor,
           f"{len(egitim_hucreleri)} hücre")

    import colab_kurulum
    yakalanan: dict = {}

    def sahte_egit(arg):
        yakalanan["arg"] = arg
        return {"en_iyi": 0.0, "devir": 0, "model_yol": ""}

    import tempfile
    egit_modulu_asil = egit_modulu.egit
    rapor_asil, modeller_asil = colab_kurulum.RAPOR, colab_kurulum.MODELLER
    egit_modulu.egit = sahte_egit      # calistir() içeride "from egit import egit" yapıyor
    try:
        # Gecici klasor: sahte egitimin "tamam" isareti gercek reports/'a yazilmasin
        with tempfile.TemporaryDirectory() as gecici:
            colab_kurulum.RAPOR = Path(gecici)
            colab_kurulum.MODELLER = Path(gecici)
            colab_kurulum.calistir("lstm", sinif_sayisi=50, yeniden=True)
    finally:
        egit_modulu.egit = egit_modulu_asil
        colab_kurulum.RAPOR = rapor_asil
        colab_kurulum.MODELLER = modeller_asil
    verilen = set(vars(yakalanan["arg"]))
    gerekli = kullanilan_alanlar(egit_modulu.egit)
    eksik = sorted(gerekli - verilen)
    bildir("Namespace, egit()'in kullandığı bütün alanları taşıyor",
           not eksik,
           f"EKSİK: {eksik}" if eksik else
           f"{len(gerekli)} gerekli / {len(verilen)} verilen")
    bildir("sonuc_oku mevcut", hasattr(colab_kurulum, "sonuc_oku"))

    # --- degerlendir() çağrısı
    deg_hucre = next((k for k in hucreler if "degerlendir_calistir" in k), None)
    bildir("defterde degerlendir çağrısı var", deg_hucre is not None)

    if deg_hucre:
        m = re.search(r"arg = argparse\.Namespace\((.*?)\)\n", deg_hucre, re.S)
        if m:
            ortam2: dict = {"argparse": argparse,
                            "model_yol": "models/ornek_en_iyi.pt"}  # dongu degiskeni
            exec("arg = argparse.Namespace(" + m.group(1) + ")", ortam2)
            verilen = set(vars(ortam2["arg"]))
            gerekli = kullanilan_alanlar(deg_modulu.degerlendir)
            eksik = sorted(gerekli - verilen)
            bildir("degerlendir Namespace'i tam", not eksik,
                   f"EKSİK: {eksik}" if eksik else
                   f"{len(gerekli)} gerekli / {len(verilen)} verilen")
        else:
            bildir("degerlendir Namespace'i çözümlenebildi", False)

    # --- Defterin kullandığı isimler gerçekten var mı?
    for ad, nesne, isim in (
            ("veri_kumesi.AutslVeriKumesi", veri_kumesi, "AutslVeriKumesi"),
            ("egit.egit", egit_modulu, "egit"),
            ("degerlendir.degerlendir", deg_modulu, "degerlendir"),
            ("paketle.paketi_ac", paketle, "paketi_ac")):
        bildir(f"{ad} mevcut", hasattr(nesne, isim))

    # --- Veri bütünlüğü kontrolü defterde duruyor mu?
    bildir("kişi çakışması kontrolü defterde var",
           any("ORTAK KISI" in k for k in hucreler))
    bildir("paket kipi defterde kullanılıyor",
           any("paket=True" in k for k in hucreler))

    print("-" * 70)
    hepsi = all(sonuc)
    print("SONUÇ: " + ("defter yapısal olarak tutarlı."
                       if hepsi else "DEFTERDE SORUN VAR."))
    sys.exit(0 if hepsi else 1)


if __name__ == "__main__":
    main()
