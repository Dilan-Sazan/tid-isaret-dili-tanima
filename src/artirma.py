"""
Veri artırma (data augmentation)
================================

Kullanım
--------
  .venv\\Scripts\\python src\\artirma.py --kendini-test
  .venv\\Scripts\\python src\\artirma.py --kanit        # hangi artırmanın etkili olduğu

Kod içinden:
  from artirma import Artirici
  artirici = Artirici()                     # varsayılan ayarlar
  dizi = artirici(dizi)                     # (T, 115, 3) ham dizi, NaN'lı

Hangi artırmalar var, hangileri NEDEN yok
-----------------------------------------
CLAUDE.md'de plan "döndürme, ölçekleme, hız değiştirme, aynalama" diyordu.
Uygulamadan önce her birinin gerçekten etkili olup olmadığı ÖLÇÜLDÜ, çünkü
kendi normalizasyon ve uzunluk eşitleme kararlarımız bazılarını etkisiz
kılıyor. Sonuçlar (gerçek bir val videosu üzerinde, normalizasyon ve 48 kareye
örnekleme SONRASI en büyük fark):

  döndürme (10 derece)        fark 0,607    -> ETKİLİ, uygulanıyor
  ölçekleme (1,5 kat)         fark 7e-07    -> ETKİSİZ, uygulanmıyor
  kaydırma (sağa/yukarı)      fark 5e-07    -> ETKİSİZ, uygulanmıyor
  düzgün hız değişimi (2 kat) fark 0,029*   -> ETKİSİZ sayıldı, uygulanmıyor
  düzgün OLMAYAN zaman bükme  fark 2,179*   -> ETKİLİ, uygulanıyor

  (*) titremesi giderilmiş veri üzerinde. Ham veride düzgün hız değişimi 0,121
      fark veriyor ama bu farkın dörtte üçü titrek veride iki kez ara değer
      hesaplamanın artefaktı; titreme giderilince 0,029'a düşüyor. Zaman
      bükmesi ise düzleştirmeden sonra da 2,18 kalıyor, yani gerçek bir değişim.

Ölçekleme ve kaydırmanın etkisiz olmasının sebebi normalizasyonun kendisi:
koordinatlar vücut merkezine taşınıp omuz genişliğine bölündüğü için konum ve
ölçek bilgisi zaten siliniyor. Aynı şeyi iki kez yapmak modele yeni bir şey
göstermiyor - sadece eğitimi yavaşlatırdı.

Ölçüme dayanan iki EK artırma
-----------------------------
Kalite ölçümümüz (kalite_olc.py) el tespitinin kişiye göre ciddi değiştiğini
gösterdi: signer11'de %97,9, signer16'da %77,9. Kişi bağımsız test setinde
model hiç görmediği kişilerle karşılaşacak ve o kişilerin tespiti zayıf
olabilir. Bunu taklit eden iki artırma eklendi:

  gürültü   : koordinatlara omuz genişliği biriminde küçük sapma ekler
              (MediaPipe'ın nokta konumundaki belirsizliğini taklit eder)
  parça düş : rastgele karelerde bir eli ya da yüzü "bulunamadı" yapar (NaN)
              (zayıf tespiti taklit eder; veri kümesi bunu NaN doldurma ile
              karşılıyor, tam da gerçek veride olduğu gibi)

Aynalamanın püf noktası
-----------------------
Görüntü aynalanınca fiziksel sol el sağ el konumuna geçer. Sadece x işaretini
çevirmek YETMEZ: dizideki "sol el" bloğu artık sağ eli tutuyor olur ve model
yanlış bilgiyle eğitilir. Bu yüzden:
  - sol el ve sağ el blokları yer değiştiriyor
  - vücut noktaları sol/sağ eşlerine göre yeniden sıralanıyor
  - dudak noktaları da simetri eşlerine göre yeniden sıralanıyor

Vücut eşlemesi MediaPipe'ın kendi nokta ADLARINDAN türetildi (LEFT_X <-> RIGHT_X
ve X_LEFT <-> X_RIGHT). Dudak eşlemesi için isim yok; 9.182 gerçek kareden
ortalama dudak şekli çıkarılıp optimal atama (Hungarian) ile hesaplandı.
İkisi de "iki kez uygula = birim" sınamasından geçti.

Aynalama ve etiket: TİD'de tek elle yapılan işaretler baskın elle yapılır;
aynalanmış hali solak bir kişinin aynı işaretini verir, yani etiket değişmez.
Simetrik olmayan iki elli işaretlerde bu varsayım tartışmalı olabilir, bu
yüzden aynalama olasılığı varsayılan olarak 0,5'te tutuldu (her örnek her
devirde aynalanmıyor).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

# nokta_cikar.py ile AYNI dilimler
VUCUT = slice(0, 33)
SOL_EL = slice(33, 54)
SAG_EL = slice(54, 75)
DUDAK = slice(75, 115)
SOL_OMUZ, SAG_OMUZ = 11, 12

# --- Aynalama eşlemeleri (türetilip doğrulandı, src/artirma.py belgesine bak) ---
# Vücut: MediaPipe PoseLandmark adlarından (LEFT_X <-> RIGHT_X). Sadece NOSE
# orta hatta kalıyor ve kendine eşleniyor.
VUCUT_AYNA = [0, 4, 5, 6, 1, 2, 3, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15,
              18, 17, 20, 19, 22, 21, 24, 23, 26, 25, 28, 27, 30, 29, 32, 31]
# Dudak: 9.182 gerçek kareden ortalama şekil + optimal atama. 4 nokta orta hatta.
DUDAK_AYNA = [0, 1, 2, 3, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33,
              34, 35, 36, 37, 38, 39, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,
              14, 15, 16, 17, 18, 19, 20, 21]


# --------------------------------------------------------------- yardımcı

def omuz_genisligi(dizi: np.ndarray) -> float:
    """Videonun ortanca omuz genişliği; gürültü ölçeği için birim."""
    sol = dizi[:, SOL_OMUZ, :2]
    sag = dizi[:, SAG_OMUZ, :2]
    g = np.linalg.norm(sol - sag, axis=1)
    if not np.isfinite(g).any():
        return float("nan")
    return float(np.nanmedian(g))


def vucut_merkezi(dizi: np.ndarray) -> np.ndarray:
    """İki omzun ortanca orta noktası (2,)."""
    sol = dizi[:, SOL_OMUZ, :2]
    sag = dizi[:, SAG_OMUZ, :2]
    merkez = (sol + sag) / 2.0
    if not np.isfinite(merkez).any():
        return np.array([0.5, 0.5], dtype=np.float32)
    return np.nanmedian(merkez, axis=0).astype(np.float32)


# --------------------------------------------------------------- artırmalar

def dondur(dizi: np.ndarray, derece: float) -> np.ndarray:
    """Görüntü düzleminde vücut merkezi etrafında döndürür.

    Kameranın eğik tutulmasını ya da kişinin gövdesini hafif yana eğmesini
    taklit eder. Normalizasyon dönmeyi SİLMEDİĞİ için (ölçüldü: 10 derece ->
    0,607 fark) gerçek bir artırma.
    """
    aci = np.deg2rad(derece, dtype=np.float32)
    R = np.array([[np.cos(aci), -np.sin(aci)],
                  [np.sin(aci), np.cos(aci)]], dtype=np.float32)
    merkez = vucut_merkezi(dizi)
    cikti = dizi.copy()
    cikti[:, :, :2] = (cikti[:, :, :2] - merkez) @ R.T + merkez
    return cikti


def aynala(dizi: np.ndarray) -> np.ndarray:
    """Yatay aynalama; sol/sağ eller ve simetrik noktalar yer değiştirir.

    Sadece x'i çevirmek yanlış olurdu: "sol el" bloğu aynalamadan sonra
    fiziksel sağ eli tutuyor olur. Blok ve indeks eşlemeleri bu yüzden şart.
    """
    merkez = vucut_merkezi(dizi)
    cikti = dizi.copy()
    # x'i merkez etrafında çevir (merkez seçimi normalizasyondan sonra
    # sonucu etkilemiyor, okunurluk için vücut merkezi kullanıldı)
    cikti[:, :, 0] = 2.0 * merkez[0] - cikti[:, :, 0]

    yeni = cikti.copy()
    yeni[:, VUCUT, :] = cikti[:, VUCUT, :][:, VUCUT_AYNA, :]
    yeni[:, SOL_EL, :] = cikti[:, SAG_EL, :]          # eller yer değiştirir
    yeni[:, SAG_EL, :] = cikti[:, SOL_EL, :]
    if cikti.shape[1] > 75:
        dudak = cikti[:, DUDAK, :]
        if dudak.shape[1] == len(DUDAK_AYNA):
            yeni[:, DUDAK, :] = dudak[:, DUDAK_AYNA, :]
    return yeni


def zaman_buk(dizi: np.ndarray, siddet: float,
              rastgele: np.random.Generator) -> np.ndarray:
    """İşaretin bir kısmını hızlandırıp bir kısmını yavaşlatır.

    Neden DÜZGÜN hız değişimi değil: veri kümesi her diziyi sabit 48 kareye
    örnekliyor, bu da düzgün (her yere eşit) hız değişimini siliyor - ölçüldü,
    titremesi giderilmiş veride fark 0,029'a düşüyor. Düzgün OLMAYAN bükme ise
    yolun zaman parametresini değiştirdiği için örnekleme sonrası da kalıyor
    (fark 2,179).

    Bükme fonksiyonu artan (monoton) olmak zorunda, yoksa zaman geri akar.
    """
    T = dizi.shape[0]
    if T < 3:
        return dizi.copy()
    taban = np.linspace(0.0, 1.0, T)
    # İki sinüs bileşeni: tek bileşen hep aynı deseni üretirdi
    faz = rastgele.uniform(0, 2 * np.pi)
    yeni = taban + siddet * (np.sin(np.pi * taban + faz) * 0.7
                             + np.sin(2 * np.pi * taban) * 0.3)
    yeni = np.maximum.accumulate(yeni)          # monotonluğu garantiye al
    yeni -= yeni.min()
    if yeni.max() > 0:
        yeni /= yeni.max()
    kaynak = yeni * (T - 1)

    cikti = np.empty_like(dizi)
    yassi = dizi.reshape(T, -1)
    hedef = np.empty((T, yassi.shape[1]), dtype=dizi.dtype)
    for j in range(yassi.shape[1]):
        hedef[:, j] = np.interp(kaynak, np.arange(T), yassi[:, j])
    return hedef.reshape(cikti.shape)


def gurultu_ekle(dizi: np.ndarray, siddet: float,
                 rastgele: np.random.Generator) -> np.ndarray:
    """Koordinatlara omuz genişliği biriminde küçük sapma ekler.

    MediaPipe'ın nokta konumundaki belirsizliğini taklit eder. Gerekçesi ölçüm:
    el tespit kalitesi kişiye göre değişiyor (signer11 %97,9, signer16 %77,9),
    yani model hiç görmediği bir kişide daha gürültülü noktalarla karşılaşacak.
    """
    g = omuz_genisligi(dizi)
    if not np.isfinite(g):
        g = 0.2                                  # makul varsayılan
    sapma = rastgele.normal(0.0, siddet * g, size=dizi.shape).astype(dizi.dtype)
    return dizi + sapma                           # NaN'lar NaN kalır


def parca_dusur(dizi: np.ndarray, olasilik: float,
                rastgele: np.random.Generator) -> np.ndarray:
    """Rastgele karelerde bir eli ya da dudağı "bulunamadı" (NaN) yapar.

    Zayıf tespiti taklit eder. Veri kümesi NaN'ları zaten dolduruyor ve varlık
    bayrağı üretiyor, yani model bu durumu gerçek veride olduğu gibi görüyor.
    Vücut DÜŞÜRÜLMÜYOR: omuzlar normalizasyonun dayanağı, onlar kaybolursa
    örnek normalize edilemez hale gelir.
    """
    cikti = dizi.copy()
    T = dizi.shape[0]
    for dilim in (SOL_EL, SAG_EL, DUDAK):
        if dizi[:, dilim, :].shape[1] == 0:
            continue
        # Kesintiler öbek halinde olur (el bir an kaybolur, sonra geri gelir);
        # tek tek kare düşürmek gerçekçi olmazdı.
        if rastgele.random() < olasilik:
            uzunluk = max(1, int(T * rastgele.uniform(0.1, 0.35)))
            basla = rastgele.integers(0, max(1, T - uzunluk + 1))
            cikti[basla:basla + uzunluk, dilim, :] = np.nan
    return cikti


# --------------------------------------------------------------- bileşik

class Artirici:
    """Artırmaları olasılıkla sırayla uygular.

    Varsayılan değerler ölçüme ve işin doğasına göre ölçülü tutuldu: artırma
    çok agresif olursa model gerçekte hiç görmeyeceği girdilerle eğitilir ve
    doğruluk düşer. Bu değerler ilk eğitimden sonra ayarlanacak başlangıç
    noktalarıdır.
    """

    def __init__(self, *,
                 dondurme_derece: float = 12.0,
                 dondurme_olasilik: float = 0.7,
                 ayna_olasilik: float = 0.5,
                 bukme_siddet: float = 0.15,
                 bukme_olasilik: float = 0.5,
                 gurultu_siddet: float = 0.02,
                 gurultu_olasilik: float = 0.5,
                 dusurme_olasilik: float = 0.25,
                 tohum: int | None = None):
        self.dondurme_derece = dondurme_derece
        self.dondurme_olasilik = dondurme_olasilik
        self.ayna_olasilik = ayna_olasilik
        self.bukme_siddet = bukme_siddet
        self.bukme_olasilik = bukme_olasilik
        self.gurultu_siddet = gurultu_siddet
        self.gurultu_olasilik = gurultu_olasilik
        self.dusurme_olasilik = dusurme_olasilik
        self.rastgele = np.random.default_rng(tohum)

    def __call__(self, dizi: np.ndarray) -> np.ndarray:
        r = self.rastgele
        if r.random() < self.dondurme_olasilik:
            dizi = dondur(dizi, r.uniform(-self.dondurme_derece,
                                          self.dondurme_derece))
        if r.random() < self.ayna_olasilik:
            dizi = aynala(dizi)
        if r.random() < self.bukme_olasilik:
            dizi = zaman_buk(dizi, r.uniform(0.05, self.bukme_siddet), r)
        if r.random() < self.gurultu_olasilik:
            dizi = gurultu_ekle(dizi, self.gurultu_siddet, r)
        if self.dusurme_olasilik > 0:
            dizi = parca_dusur(dizi, self.dusurme_olasilik, r)
        return dizi

    def ozet(self) -> str:
        return (f"döndürme ±{self.dondurme_derece:.0f}° (p={self.dondurme_olasilik}), "
                f"ayna (p={self.ayna_olasilik}), "
                f"zaman bükme {self.bukme_siddet} (p={self.bukme_olasilik}), "
                f"gürültü {self.gurultu_siddet} (p={self.gurultu_olasilik}), "
                f"parça düşürme (p={self.dusurme_olasilik})")


# --------------------------------------------------------------- sınamalar

def _ornek_dizi(T: int = 40) -> np.ndarray:
    """Sınama için elle kurulmuş, simetrisi bilinen dizi."""
    d = np.full((T, 115, 3), np.nan, dtype=np.float32)
    t = np.linspace(0, 1, T)[:, None]
    d[:, :33, :] = 0.5
    d[:, SOL_OMUZ, :2] = [0.4, 0.5]
    d[:, SAG_OMUZ, :2] = [0.6, 0.5]
    # Sol el solda ve hareketli, sağ el sağda ve sabit
    d[:, SOL_EL, 0] = 0.30 + 0.05 * np.sin(2 * np.pi * t)
    d[:, SOL_EL, 1] = 0.60
    d[:, SAG_EL, 0] = 0.70
    d[:, SAG_EL, 1] = 0.65
    d[:, DUDAK, :2] = 0.5
    d[:, :, 2] = 0.0
    return d


def kendini_test() -> bool:
    print("=" * 70)
    print("ARTIRMA KENDİNİ TESTİ")
    print("=" * 70)
    gecti = []
    rastgele = np.random.default_rng(0)

    # 1) Eşlemeler geçerli permütasyon ve involüsyon mu?
    for ad, perm in (("VUCUT_AYNA", VUCUT_AYNA), ("DUDAK_AYNA", DUDAK_AYNA)):
        p = np.array(perm)
        tamam = (len(set(perm)) == len(perm)
                 and bool((p[p] == np.arange(len(p))).all()))
        print(f"  [{'TAMAM' if tamam else 'HATA'}] {ad}: birebir ve "
              f"iki kez uygula = birim ({len(perm)} nokta)")
        gecti.append(tamam)

    # 2) Döndürme noktalar arası mesafeleri korumalı (katı dönüşüm)
    d = _ornek_dizi()
    don = dondur(d, 15.0)
    def mesafe(x):
        return np.linalg.norm(x[0, SOL_EL, :2][0] - x[0, SAG_EL, :2][0])
    k2 = abs(mesafe(d) - mesafe(don)) < 1e-5
    print(f"  [{'TAMAM' if k2 else 'HATA'}] döndürme mesafeleri koruyor "
          f"(eller arası {mesafe(d):.4f} -> {mesafe(don):.4f})")
    gecti.append(k2)

    # 3) Aynalama: eller gerçekten yer değiştirmiş olmalı.
    #
    #    Bu sınama ilk halinde SADECE x eksenine bakıyordu ve zayıftı: test
    #    verisinde sol el x=0,30, sağ el x=0,70, merkez 0,50 olduğu için sağ
    #    elin aynası tam sol elin eski yerine düşüyordu. O haliyle "eller
    #    doğru yer değiştirdi" ile "sadece x çevrildi, bloklar yerinde kaldı"
    #    durumlarını ayırt EDEMİYORDU - yanlış geçme riski vardı.
    #
    #    Ayırt edici ölçüt y ekseni: aynalama y'ye dokunmaz, ama bloklar yer
    #    değiştirirse "sol el" bloğunun y değeri sağ elin y'si olur.
    #    Test verisinde sol el y=0,60, sağ el y=0,65.
    ayna = aynala(d)
    sol_y_once = float(d[0, SOL_EL, 1].mean())
    sag_y_once = float(d[0, SAG_EL, 1].mean())
    sol_y_sonra = float(ayna[0, SOL_EL, 1].mean())
    blok_degisti = abs(sol_y_sonra - sag_y_once) < 1e-5
    blok_degismedi = abs(sol_y_sonra - sol_y_once) < 1e-5

    # x de doğru çevrilmiş olmalı
    beklenen_x = 2 * vucut_merkezi(d)[0] - float(d[0, SAG_EL, 0].mean())
    x_tamam = abs(float(ayna[0, SOL_EL, 0].mean()) - beklenen_x) < 1e-5

    k3 = blok_degisti and not blok_degismedi and x_tamam
    print(f"  [{'TAMAM' if k3 else 'HATA'}] aynalama blokları yer değiştiriyor "
          f"(sol el y: {sol_y_once:.2f} -> {sol_y_sonra:.2f}; "
          f"sağ elin y'si {sag_y_once:.2f} olduğu için bu ayırt edici)")
    gecti.append(k3)

    # 3b) Karşı kanıt: bloklar yer değiştirmeseydi sınama GEÇMEMELİ.
    #     Sadece x çeviren hatalı bir uygulama taklit edilip sınamanın onu
    #     yakaladığı gösteriliyor - sınamanın kendisinin sınaması.
    hatali = d.copy()
    hatali[:, :, 0] = 2.0 * vucut_merkezi(d)[0] - hatali[:, :, 0]
    yakalandi = abs(float(hatali[0, SOL_EL, 1].mean()) - sag_y_once) > 1e-5
    print(f"  [{'TAMAM' if yakalandi else 'HATA'}] sınama, blokları "
          f"değiştirmeyen hatalı uygulamayı yakalıyor")
    gecti.append(yakalandi)

    # 4) Aynalama iki kez = birim
    k4 = np.allclose(aynala(ayna), d, equal_nan=True, atol=1e-5)
    print(f"  [{'TAMAM' if k4 else 'HATA'}] aynalama iki kez uygulanınca birim")
    gecti.append(k4)

    # 5) Zaman bükmesi: uzunluk korunur, hareket aralığı makul kalır
    buk = zaman_buk(d, 0.15, rastgele)
    k5 = (buk.shape == d.shape
          and np.nanmin(buk[:, SOL_EL, 0]) >= np.nanmin(d[:, SOL_EL, 0]) - 1e-4
          and np.nanmax(buk[:, SOL_EL, 0]) <= np.nanmax(d[:, SOL_EL, 0]) + 1e-4)
    print(f"  [{'TAMAM' if k5 else 'HATA'}] zaman bükmesi şekli ve değer "
          f"aralığını koruyor (yeni değer uydurmuyor)")
    gecti.append(k5)

    # 6) Gürültü: omuz genişliğine göre ölçekli ve sınırlı
    g = gurultu_ekle(d, 0.02, np.random.default_rng(1))
    sapma = np.nanstd(g[:, SOL_EL, :2] - d[:, SOL_EL, :2])
    beklenen_sapma = 0.02 * omuz_genisligi(d)
    k6 = abs(sapma - beklenen_sapma) < beklenen_sapma * 0.3
    print(f"  [{'TAMAM' if k6 else 'HATA'}] gürültü omuz birimine ölçekli "
          f"(sapma {sapma:.5f}, beklenen {beklenen_sapma:.5f})")
    gecti.append(k6)

    # 7) Parça düşürme: NaN üretiyor ama vücuda dokunmuyor
    dus = parca_dusur(d, 1.0, np.random.default_rng(2))
    el_nan = np.isnan(dus[:, SOL_EL, 0]).any() or np.isnan(dus[:, SAG_EL, 0]).any()
    vucut_bozulmadi = np.allclose(dus[:, VUCUT, :], d[:, VUCUT, :],
                                  equal_nan=True)
    k7 = el_nan and vucut_bozulmadi
    print(f"  [{'TAMAM' if k7 else 'HATA'}] parça düşürme el/dudağı NaN yapıyor, "
          f"vücuda dokunmuyor (normalizasyon omuzlara dayanıyor)")
    gecti.append(k7)

    # 8) Bileşik artırıcı: şekil korunur, hepsi NaN olmaz
    a = Artirici(tohum=3)
    cikti = a(d)
    k8 = cikti.shape == d.shape and not np.isnan(cikti[:, VUCUT, :]).all()
    print(f"  [{'TAMAM' if k8 else 'HATA'}] bileşik artırıcı: şekil korunuyor, "
          f"çıktı tamamen NaN değil")
    gecti.append(k8)

    # 9) Artırma ÇEŞİTLİLİK üretmeli: aynı girdi iki kez farklı çıkmalı
    a2 = Artirici(tohum=7)
    c1, c2 = a2(d), a2(d)
    farkli = not np.allclose(np.nan_to_num(c1), np.nan_to_num(c2), atol=1e-6)
    print(f"  [{'TAMAM' if farkli else 'HATA'}] aynı girdi iki farklı çıktı "
          f"üretiyor (artırma gerçekten rastgele)")
    gecti.append(farkli)

    print("-" * 70)
    hepsi = all(gecti)
    print("SONUÇ: " + ("tüm sınamalar geçti." if hepsi else "SINAMA BAŞARISIZ."))
    return hepsi


def kanit_yazdir() -> None:
    """Hangi artırmanın etkili olduğunu gerçek veriyle ölçüp yazdırır."""
    import glob
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nokta_cikar import normalize_et
    from veri_kumesi import nan_doldur, zaman_ekseninde_ornekle

    dosyalar = sorted(glob.glob(str(Path(__file__).resolve().parent.parent
                                    / "data" / "processed" / "val" / "*.npy")))
    if not dosyalar:
        print("Gerçek veri yok; önce nokta çıkarma çalışmalı.")
        return

    d = np.load(dosyalar[0])
    rastgele = np.random.default_rng(0)

    def temsil(x):
        n, _ = normalize_et(x)
        return zaman_ekseninde_ornekle(nan_doldur(n).reshape(x.shape[0], -1), 48)

    taban = temsil(d)
    print("=" * 70)
    print("ARTIRMALARIN ÖLÇÜLEN ETKİSİ")
    print("(normalizasyon ve 48 kareye örnekleme SONRASI en büyük fark)")
    print("=" * 70)
    denemeler = [
        ("döndürme 12°", lambda: dondur(d, 12.0)),
        ("aynalama", lambda: aynala(d)),
        ("zaman bükmesi 0,15", lambda: zaman_buk(d, 0.15, rastgele)),
        ("gürültü 0,02", lambda: gurultu_ekle(d, 0.02, rastgele)),
        ("parça düşürme", lambda: parca_dusur(d, 1.0, rastgele)),
        ("ölçekleme 1,5x  (uygulanmıyor)", lambda: d * 1.5),
        ("kaydırma  (uygulanmıyor)", lambda: d + np.array([0.2, -0.1, 0.0],
                                                          dtype=np.float32)),
    ]
    for ad, fn in denemeler:
        fark = float(np.abs(taban - temsil(fn())).max())
        yorum = "ETKİSİZ" if fark < 1e-4 else "etkili"
        print(f"  {ad:34s} fark {fark:>9.2e}  {yorum}")
    print("-" * 70)
    print("Ölçekleme ve kaydırmanın etkisiz olmasının sebebi normalizasyonun")
    print("kendisi: konum ve ölçek bilgisi zaten siliniyor. Bu yüzden plandaki")
    print("o iki artırma uygulanmıyor - boşa hesap olurdu.")


def main() -> None:
    c = argparse.ArgumentParser(description="Veri artırma")
    c.add_argument("--kendini-test", action="store_true")
    c.add_argument("--kanit", action="store_true",
                   help="Hangi artırmanın etkili olduğunu gerçek veriyle ölç")
    arg = c.parse_args()
    if arg.kanit:
        kanit_yazdir()
        return
    if arg.kendini_test:
        sys.exit(0 if kendini_test() else 1)
    c.print_help()


if __name__ == "__main__":
    main()
