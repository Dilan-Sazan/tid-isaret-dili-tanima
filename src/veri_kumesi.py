"""
AUTSL nokta dizilerini PyTorch veri kümesi olarak sunar
=======================================================

Kullanım
--------
  # Kendini sına (veri varsa gerçek dosyalarla, yoksa yapay veriyle)
  .venv\\Scripts\\python src\\veri_kumesi.py --kendini-test

  # Bir bölümün özetini gör
  .venv\\Scripts\\python src\\veri_kumesi.py --bolum val
  .venv\\Scripts\\python src\\veri_kumesi.py --bolum val --sinif-sayisi 50

Kod içinden:
  from veri_kumesi import AutslVeriKumesi, yukleyici_olustur
  egitim = AutslVeriKumesi("train", sinif_sayisi=50)
  yukleyici = yukleyici_olustur(egitim, yigin=32, karistir=True)

Ne yapıyor?
-----------
`nokta_cikar.py` her videoyu (kare, 115, 3) şeklinde HAM koordinatlarla
kaydetti; eksik noktalar NaN. Model bunu doğrudan yiyemez. Bu modül aradaki
dört işi yapıyor:

1. NORMALİZASYON — koordinatları vücut merkezine taşıyıp omuz genişliğine böler.
   `nokta_cikar.normalize_et` fonksiyonu kullanılıyor (orada sınanmış).
   Kişinin kameraya uzaklığı ve kadrajdaki yeri böylece sonucu etkilemiyor.

2. VARLIK BAYRAKLARI — NaN'ları doldurmadan ÖNCE her kare için "bu parça
   bulundu mu?" bilgisi 4 sayı olarak (gövde, sol el, sağ el, yüz) çıkarılıyor
   ve özniteliklere ekleniyor. Böylece model "el yok" ile "el şurada" durumunu
   ayırt edebiliyor. Doldurduktan sonra bu bilgi kaybolurdu.

3. NaN DOLDURMA — her noktanın zaman serisi önce ileri, sonra geri yönde son
   görülen değerle dolduruluyor. El bir an kaybolup geri geldiğinde en yakın
   gerçek konumu kullanmak, sıfır yazmaktan çok daha az yanıltıcı. Hiç
   bulunamayan parçalar sıfır kalıyor (normalizasyon sonrası sıfır = omuz
   ortası, varlık bayrağı da 0 olduğu için model durumu biliyor).

4. UZUNLUK EŞİTLEME — videolar 7 ile 101 kare arasında. İki yöntem var:

   `yeniden_ornekle` (VARSAYILAN): zaman ekseni doğrusal ara değerle sabit
     uzunluğa (64 kare) getiriliyor. 64 sayısı ÖLÇÜLEREK seçildi: val
     bölümündeki 3.441 videonun ortancası 60 kare. İlk seçimimiz 48'di ve
     videoların %81'ini sıkıştırıyordu (en kötü 2,38 kat). 64 ile bu oran
     %32'ye, en kötü sıkışma 1,78 kata iniyor; videoların çoğunluğu artık
     sıkıştırılmak yerine geriliyor - gerilme ara değer ekler, bilgi
     kaybetmez; sıkıştırma kaybeder. Üç faydası var: (a) bütün diziler aynı uzunlukta,
     maske gerekmiyor; (b) işaret HIZINDAN bağımsız hale geliyor, yavaş ve
     hızlı yapılmış aynı işaret aynı diziye düşüyor; (c) CLAUDE.md'de not
     edilen 30 FPS / 15 FPS uyuşmazlığını kökünden çözüyor - canlı kamera
     kaç FPS olursa olsun dizi aynı uzunluğa getiriliyor.
     Bedeli: işaretin SÜRESİ bilgisi kayboluyor.

   `doldur`: kısa diziler sıfırla uzatılıyor, uzunlar kırpılıyor, maske
     döndürülüyor. Süre bilgisi korunuyor ama FPS farkına duyarlı.

Öznitelik boyutu
----------------
  115 nokta x 3 koordinat + 4 varlık bayrağı = kare başına 349 sayı
Bir örnek: (uzunluk, 349) float32 tensör + sınıf numarası (int64).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nokta_cikar import normalize_et                      # noqa: E402

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

PROJE_KOK = Path(__file__).resolve().parent.parent
ISLENMIS = PROJE_KOK / "data" / "processed"
ETIKET = PROJE_KOK / "data" / "labels"

# nokta_cikar.py ile AYNI dilimler olmak zorunda
VUCUT = slice(0, 33)
SOL_EL = slice(33, 54)
SAG_EL = slice(54, 75)
YUZ = slice(75, None)
# Vücudun 25-32 aralığı kalça/bacak: AUTSL üst gövde çerçeveli olduğu için
# bunlar genelde kadraj dışında ve MediaPipe tahminle uyduruyor (ölçüldü:
# y değerleri 1'i aşıyor). İstenirse atılabilsin diye ayrı tutuluyor.
BACAK = list(range(25, 33))

ETIKET_DOSYASI = {"train": "train_labels.csv",
                  "val": "val_labels.csv",
                  "test": "test_labels.csv"}


# --------------------------------------------------------------- etiketler

def etiketleri_oku(bolum: str) -> dict[str, int]:
    """signerX_sampleY -> sınıf numarası."""
    yol = ETIKET / ETIKET_DOSYASI[bolum]
    if not yol.exists():
        raise FileNotFoundError(f"Etiket dosyası yok: {yol}")
    eslem = {}
    with yol.open(encoding="utf-8") as f:
        for satir in csv.reader(f):
            if len(satir) >= 2:
                try:
                    eslem[satir[0].strip()] = int(satir[1])
                except ValueError:
                    continue                       # başlık satırı varsa atla
    return eslem


def sinif_adlari() -> dict[int, tuple[str, str]]:
    """sınıf numarası -> (Türkçe, İngilizce) işaret adı."""
    yol = ETIKET / "SignList_ClassId_TR_EN.csv"
    adlar = {}
    if not yol.exists():
        return adlar
    with yol.open(encoding="utf-8") as f:
        for satir in list(csv.reader(f))[1:]:
            if len(satir) >= 3:
                try:
                    adlar[int(satir[0])] = (satir[1], satir[2])
                except ValueError:
                    continue
    return adlar


def kalite_oku(bolum: str) -> dict[str, float]:
    """Video adı -> en az bir el bulunma oranı (varsa).

    İki kaynağa bakar: nokta_cikar.py'nin yazdığı rapor ve kalite_olc.py'nin
    .npy'lerden türettiği rapor. İkincisi daha güvenilir (her dosyayı kapsar),
    o yüzden varsa o kazanır.
    """
    oranlar: dict[str, float] = {}
    for ad in (f"{bolum}_kalite.csv", f"{bolum}_kalite_turetilmis.csv"):
        yol = ISLENMIS / ad
        if not yol.exists():
            continue
        with yol.open(encoding="utf-8") as f:
            for satir in csv.DictReader(f):
                try:
                    oranlar[satir["ad"]] = float(satir["en_az_bir_el_oran"])
                except (KeyError, ValueError, TypeError):
                    continue
    return oranlar


# --------------------------------------------------------------- dönüşümler

def varlik_bayraklari(dizi: np.ndarray) -> np.ndarray:
    """Her kare için (gövde, sol el, sağ el, yüz) bulundu mu? -> (T, 4) 0/1."""
    T = dizi.shape[0]
    bayrak = np.zeros((T, 4), dtype=np.float32)
    for i, dilim in enumerate((VUCUT, SOL_EL, SAG_EL, YUZ)):
        parca = dizi[:, dilim, 0]
        if parca.shape[1] == 0:
            continue                               # yüz noktası saklanmamışsa
        bayrak[:, i] = (~np.isnan(parca)).any(axis=1).astype(np.float32)
    return bayrak


def nan_doldur(dizi: np.ndarray) -> np.ndarray:
    """Her noktanın zaman serisini ileri, sonra geri yönde doldurur.

    Vektörleştirilmiş uygulama: 36 bin videoda döngüyle doldurmak yavaş olurdu.
    Mantık: her zaman adımı için "o ana kadarki son geçerli indeks"i hesapla,
    sonra o indeksten oku.
    """
    T = dizi.shape[0]
    d = dizi.reshape(T, -1).copy()                 # (T, P*3)
    gecerli = ~np.isnan(d)

    # İleri doldurma
    indeks = np.where(gecerli, np.arange(T)[:, None], 0)
    indeks = np.maximum.accumulate(indeks, axis=0)
    d = np.take_along_axis(d, indeks, axis=0)

    # Geri doldurma (baştaki NaN'lar için): diziyi ters çevirip aynı işlem
    gecerli = ~np.isnan(d)
    ters = d[::-1]
    g_ters = gecerli[::-1]
    indeks = np.where(g_ters, np.arange(T)[:, None], 0)
    indeks = np.maximum.accumulate(indeks, axis=0)
    d = np.take_along_axis(ters, indeks, axis=0)[::-1]

    # Hiç görülmemiş noktalar hâlâ NaN: sıfırla
    d = np.nan_to_num(d, nan=0.0)
    return d.reshape(dizi.shape)


def _ornekle_dongulu(dizi: np.ndarray, uzunluk: int) -> np.ndarray:
    """İlk (yavaş) uygulama. Sadece doğruluk karşılaştırması için saklanıyor."""
    T = dizi.shape[0]
    if T == uzunluk:
        return dizi
    if T == 1:
        return np.repeat(dizi, uzunluk, axis=0)
    eski = np.linspace(0.0, 1.0, T)
    yeni = np.linspace(0.0, 1.0, uzunluk)
    yassi = dizi.reshape(T, -1)
    cikti = np.empty((uzunluk, yassi.shape[1]), dtype=np.float32)
    for j in range(yassi.shape[1]):
        cikti[:, j] = np.interp(yeni, eski, yassi[:, j])
    return cikti.reshape((uzunluk,) + dizi.shape[1:])


def zaman_ekseninde_ornekle(dizi: np.ndarray, uzunluk: int) -> np.ndarray:
    """Zaman eksenini doğrusal ara değerle sabit uzunluğa getirir.

    VEKTÖRLEŞTİRİLMİŞ. İlk sürüm 325 sütun üzerinde Python döngüsüyle
    `np.interp` çağırıyordu ve ÖLÇÜLDÜ: örnek başına 3,26 ms, yani veri
    okuma maliyetinin yarısı. 28.142 örneklik bir devirde 90 saniye;
    40 devir x 3 model karşılaştırmasında saatler ediyordu.

    Doğrusal ara değerin hesabı basit: her hedef konum için alt komşunun
    indeksi ve kesirli payı bulunup iki komşunun ağırlıklı ortalaması alınır.
    Bu hesap bütün sütunlarda AYNI olduğu için tek seferde hepsine birden
    uygulanabiliyor; döngüye gerek yok.

    Çıktının eski uygulamayla BİREBİR aynı olduğu kendini testinde sınanıyor.
    Bu fonksiyon hem eğitimde hem canlı uygulamada kullanıldığı için
    çıktısının sessizce değişmesi modeli bozardı.
    """
    T = dizi.shape[0]
    if T == uzunluk:
        return dizi
    if T == 1:
        return np.repeat(dizi, uzunluk, axis=0)

    yassi = dizi.reshape(T, -1)
    # Hedef konumlar, kaynak dizinin indeks ekseninde: [0, T-1] arasina yayili
    konum = np.linspace(0.0, T - 1.0, uzunluk)
    alt = np.floor(konum).astype(np.intp)
    alt = np.minimum(alt, T - 2)                  # son nokta icin tasma korumasi
    pay = (konum - alt).astype(np.float32)[:, None]

    cikti = yassi[alt] * (1.0 - pay) + yassi[alt + 1] * pay
    return cikti.astype(np.float32).reshape((uzunluk,) + dizi.shape[1:])


# --------------------------------------------------------------- veri kümesi

class AutslVeriKumesi:
    """AUTSL nokta dizilerini model girdisine çeviren veri kümesi.

    PyTorch'un `Dataset` arayüzünü uygular (__len__ ve __getitem__). PyTorch
    import edilemezse de çalışır ve numpy döndürür; böylece veri hazırlığını
    torch kurulu olmayan bir ortamda da sınayabiliyoruz.
    """

    def __init__(self, bolum: str, *,
                 uzunluk: int = 64,
                 uzunluk_yontemi: str = "yeniden_ornekle",
                 sinif_sayisi: int | None = None,
                 siniflar: list[int] | None = None,
                 bacaklari_at: bool = True,
                 normalize: bool = True,
                 varlik_ekle: bool = True,
                 en_az_el_orani: float = 0.0,
                 artirici=None,
                 paket: bool = False,
                 paket_bellege_al: bool = False,
                 torch_dondur: bool = True):
        if bolum not in ETIKET_DOSYASI:
            raise ValueError(f"bilinmeyen bölüm: {bolum}")

        self.bolum = bolum
        self.uzunluk = uzunluk
        self.uzunluk_yontemi = uzunluk_yontemi
        self.bacaklari_at = bacaklari_at
        self.normalize = normalize
        self.varlik_ekle = varlik_ekle
        # Artirici YALNIZCA egitim kumesine verilmeli. Dogrulama/test setine
        # artirma uygulamak olcumu gurultulu ve karsilastirilamaz yapar:
        # her degerlendirmede farkli bir veri gormus olurduk.
        self.artirici = artirici
        self.torch_dondur = torch_dondur

        # Iki okuma kipi: tek tek .npy dosyalari ya da tek paket.
        # Paket kipi Colab icin: 36.302 kucuk dosyayi Drive'a yuklemek
        # pratik degil. Paket BELLEK ESLEMELI aciliyor, yani 2,3 GB'lik
        # train paketi RAM'e alinmiyor; sadece okunan dilimler sayfalaniyor.
        # On isleme adimlari iki kipte de AYNI kod, yani sonuc degismiyor.
        self.paket_modu = paket
        self.paket_veri = None
        self.paket_indeks: dict[str, tuple[int, int, int]] = {}

        if paket:
            from paketle import paketi_ac
            self.paket_veri, self.paket_indeks = paketi_ac(
                bolum, bellege_al=paket_bellege_al)
        else:
            klasor = ISLENMIS / bolum
            if not klasor.exists():
                raise FileNotFoundError(
                    f"{klasor} yok. Önce nokta çıkarma çalışmalı "
                    f"(src/nokta_cikar.py).")

        etiketler = etiketleri_oku(bolum)
        kalite = kalite_oku(bolum)

        # Hangi sınıflar?
        if siniflar is not None:
            secili = set(siniflar)
        elif sinif_sayisi is not None:
            secili = set(sorted(set(etiketler.values()))[:sinif_sayisi])
        else:
            secili = None

        self.ornekler: list[tuple[Path, int]] = []
        self.atlanan = {"etiket_yok": 0, "sinif_disi": 0, "kalite": 0}

        # Paket kipinde de ornekler (yol, sinif) ciftleri olarak tutuluyor;
        # yol gercek bir dosya degil ama Path(ad).stem = ad oldugu icin
        # kisi ayirma ve raporlama kodlari degismeden calisiyor.
        kaynak = ([Path(a) for a in sorted(self.paket_indeks)] if paket
                  else sorted(klasor.glob("*.npy")))
        for yol in kaynak:
            ad = yol.stem
            if ad not in etiketler:
                self.atlanan["etiket_yok"] += 1
                continue
            sinif = etiketler[ad]
            if secili is not None and sinif not in secili:
                self.atlanan["sinif_disi"] += 1
                continue
            if en_az_el_orani > 0 and ad in kalite and kalite[ad] < en_az_el_orani:
                self.atlanan["kalite"] += 1
                continue
            self.ornekler.append((yol, sinif))

        # Sınıf numaralarını 0..N-1 aralığına yeniden eşle. Alt küme seçildiğinde
        # şart: 226 sınıftan 50'si seçildiyse model 50 çıkış üretmeli, ama
        # etiketler hâlâ 0-225 arasında numaralı.
        gorulen = sorted({s for _, s in self.ornekler})
        self.sinif_eslem = {ger: yeni for yeni, ger in enumerate(gorulen)}
        self.ters_eslem = {yeni: ger for ger, yeni in self.sinif_eslem.items()}
        self.sinif_adedi = len(gorulen)

    # ---------------------------------------------------------- arayüz

    def __len__(self) -> int:
        return len(self.ornekler)

    def __getitem__(self, i: int):
        yol, gercek_sinif = self.ornekler[i]
        if self.paket_modu:
            b, u, _ = self.paket_indeks[yol.stem]
            dizi = np.asarray(self.paket_veri[b:b + u], dtype=np.float32)
        else:
            dizi = np.load(yol).astype(np.float32)      # (T, P, 3), NaN'lı

        # 0) Artirma (varsa). Sirasi onemli: artirmadan SONRA varlik
        #    bayraklari cikariliyor, cunku parca dusurme artirmasi yeni NaN
        #    uretiyor ve modelin o eksikligi gormesi gerekiyor.
        if self.artirici is not None:
            dizi = self.artirici(dizi)

        # 1) Varlık bayrakları: NaN doldurmadan ÖNCE çıkarılmalı
        bayrak = varlik_bayraklari(dizi) if self.varlik_ekle else None

        # 2) Normalizasyon (NaN'lar korunur)
        if self.normalize:
            dizi, _ = normalize_et(dizi)

        # 3) NaN doldurma
        dizi = nan_doldur(dizi)

        # 4) Gereksiz noktaları at (bacaklar)
        if self.bacaklari_at:
            tut = [j for j in range(dizi.shape[1]) if j not in BACAK]
            dizi = dizi[:, tut, :]

        # 5) Yassılaştır ve varlık bayraklarını ekle
        T = dizi.shape[0]
        oznitelik = dizi.reshape(T, -1)
        if bayrak is not None:
            oznitelik = np.concatenate([oznitelik, bayrak], axis=1)

        # 6) Uzunluk eşitleme
        maske = None
        if self.uzunluk_yontemi == "yeniden_ornekle":
            oznitelik = zaman_ekseninde_ornekle(oznitelik, self.uzunluk)
        else:                                            # "doldur"
            maske = np.zeros(self.uzunluk, dtype=np.float32)
            maske[:min(T, self.uzunluk)] = 1.0
            if T < self.uzunluk:
                dolgu = np.zeros((self.uzunluk - T, oznitelik.shape[1]),
                                 dtype=np.float32)
                oznitelik = np.concatenate([oznitelik, dolgu], axis=0)
            else:
                oznitelik = oznitelik[:self.uzunluk]

        oznitelik = np.ascontiguousarray(oznitelik, dtype=np.float32)
        etiket = self.sinif_eslem[gercek_sinif]

        if self.torch_dondur:
            try:
                import torch
                x = torch.from_numpy(oznitelik)
                y = torch.tensor(etiket, dtype=torch.long)
                if maske is not None:
                    return x, y, torch.from_numpy(maske)
                return x, y
            except ImportError:
                pass
        if maske is not None:
            return oznitelik, etiket, maske
        return oznitelik, etiket

    # ---------------------------------------------------------- bilgi

    @property
    def oznitelik_boyutu(self) -> int:
        """Kare başına sayı adedi. Bir örnek okumadan hesaplanır."""
        if not self.ornekler:
            return 0
        if self.paket_modu:
            nokta = int(self.paket_veri.shape[1])
        else:
            nokta = np.load(self.ornekler[0][0], mmap_mode="r").shape[1]
        if self.bacaklari_at:
            nokta -= len(BACAK)
        return nokta * 3 + (4 if self.varlik_ekle else 0)

    def ozet(self) -> None:
        adlar = sinif_adlari()
        print("=" * 66)
        print(f"BÖLÜM: {self.bolum}")
        print("=" * 66)
        print(f"  örnek sayısı      : {len(self.ornekler)}")
        print(f"  sınıf sayısı      : {self.sinif_adedi}")
        print(f"  öznitelik boyutu  : {self.oznitelik_boyutu} "
              f"(kare başına sayı)")
        print(f"  dizi uzunluğu     : {self.uzunluk} "
              f"({self.uzunluk_yontemi})")
        print(f"  atlananlar        : {self.atlanan}")
        print(f"  artırma           : "
              f"{self.artirici.ozet() if self.artirici else 'kapalı'}")

        if not self.ornekler:
            return

        # Sınıf dengesi
        sayim: dict[int, int] = {}
        for _, s in self.ornekler:
            sayim[s] = sayim.get(s, 0) + 1
        adet = np.array(list(sayim.values()))
        print(f"  sınıf başına örnek: ortalama {adet.mean():.1f}, "
              f"en az {adet.min()}, en çok {adet.max()}")

        # Kişi dağılımı
        kisiler: dict[str, int] = {}
        for yol, _ in self.ornekler:
            k = yol.stem.split("_")[0]
            kisiler[k] = kisiler.get(k, 0) + 1
        print(f"  kişi sayısı       : {len(kisiler)}  "
              f"({', '.join(f'{k}:{v}' for k, v in sorted(kisiler.items()))})")

        if adlar:
            ilk = sorted(sayim)[:5]
            print("  ilk sınıflar      : " + ", ".join(
                f"{s}={adlar.get(s, ('?', '?'))[0]}" for s in ilk))


def yukleyici_olustur(veri_kumesi: AutslVeriKumesi, *, yigin: int = 32,
                      karistir: bool = False, isci: int = 0):
    """PyTorch DataLoader üretir.

    isci=0 varsayılan: Windows'ta çoklu işçi her yığında süreç başlatma
    maliyeti getiriyor ve .npy okumak zaten hızlı. Darboğaz olursa artırılır.
    """
    from torch.utils.data import DataLoader
    return DataLoader(veri_kumesi, batch_size=yigin, shuffle=karistir,
                      num_workers=isci, drop_last=False)


# --------------------------------------------------------------- kendini test

def _yapay_dizi(T: int = 40, P: int = 115) -> np.ndarray:
    """Sınama için yapay nokta dizisi: omuzlar yerinde, bir el kısmen kayıp."""
    rng = np.random.default_rng(0)
    d = rng.normal(0.5, 0.05, size=(T, P, 3)).astype(np.float32)
    d[:, 11, :2] = [0.4, 0.5]          # sol omuz
    d[:, 12, :2] = [0.6, 0.5]          # sağ omuz
    d[5:15, SOL_EL, :] = np.nan        # sol el 10 karede kayıp
    d[:, YUZ, :] = np.nan              # yüz hiç bulunamamış
    return d


def kendini_test() -> bool:
    print("=" * 66)
    print("VERİ KÜMESİ KENDİNİ TESTİ")
    print("=" * 66)
    gecti = []

    # 1) Varlık bayrakları doğru mu?
    d = _yapay_dizi()
    b = varlik_bayraklari(d)
    k1 = (b[:, 0] == 1).all() and (b[5:15, 1] == 0).all() and \
         (b[0, 1] == 1) and (b[:, 3] == 0).all()
    print(f"  [{'TAMAM' if k1 else 'HATA'}] varlık bayrakları "
          f"(gövde hep var, sol el 5-15 arası yok, yüz hiç yok)")
    gecti.append(k1)

    # 2) NaN doldurma: çıktıda NaN kalmamalı, bilinen değerler bozulmamalı
    dd = nan_doldur(d)
    k2 = not np.isnan(dd).any()
    # Sol el, kayboluşundan hemen önceki değerle dolmalı
    k2b = np.allclose(dd[5, SOL_EL, :], d[4, SOL_EL, :])
    print(f"  [{'TAMAM' if k2 else 'HATA'}] doldurma sonrası NaN kalmadı")
    print(f"  [{'TAMAM' if k2b else 'HATA'}] kayıp el son görülen konumla doldu")
    gecti += [k2, k2b]

    # 3) Hiç görülmeyen parça sıfır olmalı
    k3 = np.allclose(dd[:, YUZ, :], 0.0)
    print(f"  [{'TAMAM' if k3 else 'HATA'}] hiç bulunamayan yüz sıfırlandı")
    gecti.append(k3)

    # 4) Yeniden örnekleme: uzunluk tam, uç değerler korunur
    for T, hedef in ((7, 48), (101, 48), (48, 48)):
        x = _yapay_dizi(T=T)
        x = nan_doldur(x).reshape(T, -1)
        y = zaman_ekseninde_ornekle(x, hedef)
        tamam = y.shape == (hedef, x.shape[1]) and \
            np.allclose(y[0], x[0], atol=1e-5) and \
            np.allclose(y[-1], x[-1], atol=1e-5)
        print(f"  [{'TAMAM' if tamam else 'HATA'}] yeniden örnekleme "
              f"{T} -> {hedef} kare (ilk ve son kare korunuyor)")
        gecti.append(tamam)

    # 4b) Vektörleştirilmiş örnekleme, eski döngülü uygulamayla aynı mı?
    #     Bu fonksiyon hem eğitimde hem canlı uygulamada kullanılıyor;
    #     çıktısının sessizce değişmesi modeli bozar ama hata vermez.
    #     Eski (yavaş) uygulama bu yüzden karşılaştırma için saklanıyor.
    rng2 = np.random.default_rng(5)
    en_buyuk = 0.0
    for T in (2, 3, 7, 40, 101):
        v = rng2.normal(size=(T, 60)).astype(np.float32)
        for hedef in (1, 2, 32, 64, 150):
            a = _ornekle_dongulu(v, hedef)
            b = zaman_ekseninde_ornekle(v, hedef)
            if a.shape != b.shape:
                en_buyuk = float("inf")
                break
            en_buyuk = max(en_buyuk, float(np.abs(a - b).max()))
    k4b = en_buyuk < 1e-5
    print(f"  [{'TAMAM' if k4b else 'HATA'}] vektörleştirilmiş örnekleme "
          f"eski uygulamayla aynı (25 durum, en büyük fark {en_buyuk:.1e})")
    gecti.append(k4b)

    # 5) Hız bağımsızlığı. Doğru kurulması gereken bir sınama:
    #
    #    İlk denemede "yavaş dizi"yi np.repeat ile, her kareyi iki kez
    #    tekrarlayarak ürettim ve sınama 0,09 farkla başarısız oldu. Sorun
    #    koddaydı değil, sınamadaydı: np.repeat merdiven basamağı gibi bir
    #    sinyal üretir, gerçekten yavaş çekilmiş bir kayıt değildir (gerçek
    #    kayıtta ara konumlar da vardır). Üstelik yapay veri rastgele gürültü
    #    olduğu için ardışık kareler arasındaki sıçrama büyük, yarım basamak
    #    kayma doğrudan hataya dönüşüyordu.
    #
    #    Doğrusu: DÜZGÜN bir yörünge tanımla (gerçek el hareketi gibi), aynı
    #    yörüngeyi farklı sayıda kareyle örnekle. Yeniden örnekleme bunları
    #    aynı diziye indirmeli - ölçtüğümüz şey "temsil kare sayısına değil
    #    hareketin YOLUNA bağlı mı?" sorusu.
    def duzgun_yorunge(kare_sayisi: int) -> np.ndarray:
        """Aynı sürekli hareketi verilen sayıda kareyle örnekler."""
        t = np.linspace(0.0, 1.0, kare_sayisi)[:, None]
        # Üç farklı frekansta düzgün hareket: elin yukarı-aşağı, sağa-sola
        # ve ileri-geri gidişini taklit eder.
        return np.concatenate([
            np.sin(2 * np.pi * t), np.cos(2 * np.pi * t),
            np.sin(4 * np.pi * t) * 0.5,
        ], axis=1).astype(np.float32)

    def fark_olc(az: int, cok: int) -> float:
        a = zaman_ekseninde_ornekle(duzgun_yorunge(az), 48)
        b = zaman_ekseninde_ornekle(duzgun_yorunge(cok), 48)
        return float(np.abs(a - b).max())

    fark_kaba = fark_olc(30, 60)        # seyrek örneklenmiş çift
    fark_ince = fark_olc(60, 120)       # iki kat yoğun örneklenmiş çift

    # İki ölçüt birlikte aranıyor:
    #  (a) fark sinyal genliğine (±1) göre küçük olmalı
    #  (b) örnekleme yoğunlaşınca fark BELİRGİN şekilde azalmalı
    # (b) kritik olan: fark doğrusal ara değerin kaçınılmaz hatasıysa
    # yoğunlukla birlikte küçülür. Mantık hatası olsaydı sabit kalırdı.
    k5 = fark_kaba < 0.02 and fark_ince < fark_kaba / 2
    print(f"  [{'TAMAM' if k5 else 'HATA'}] hız bağımsızlığı: "
          f"30-60 kare farkı {fark_kaba:.5f}, 60-120 kare farkı {fark_ince:.5f}")
    print(f"           (yoğunluk artınca fark {fark_kaba / max(fark_ince, 1e-12):.1f} "
          f"kat azaldı -> kalan fark ara değer hatası, mantık hatası değil)")
    gecti.append(k5)

    # 6) Gerçek veri varsa onunla da dene
    gercek = sorted((ISLENMIS / "val").glob("*.npy")) if (ISLENMIS / "val").exists() else []
    if gercek:
        try:
            vk = AutslVeriKumesi("val", torch_dondur=False)
            x, y = vk[0]
            k6 = (x.shape == (vk.uzunluk, vk.oznitelik_boyutu)
                  and not np.isnan(x).any() and 0 <= y < vk.sinif_adedi)
            print(f"  [{'TAMAM' if k6 else 'HATA'}] gerçek veri: "
                  f"şekil {x.shape}, etiket {y}, NaN yok")
            gecti.append(k6)
        except Exception as hata:
            print(f"  [HATA] gerçek veriyle deneme: {type(hata).__name__}: {hata}")
            gecti.append(False)
    else:
        print("  [atla] gerçek veri yok, sadece yapay veriyle sınandı")

    print("-" * 66)
    hepsi = all(gecti)
    print("SONUÇ: " + ("tüm sınamalar geçti." if hepsi else "SINAMA BAŞARISIZ."))
    return hepsi


def main() -> None:
    c = argparse.ArgumentParser(description="AUTSL veri kümesi")
    c.add_argument("--bolum", choices=["train", "val", "test"])
    c.add_argument("--uzunluk", type=int, default=64)
    c.add_argument("--uzunluk-yontemi", choices=["yeniden_ornekle", "doldur"],
                   default="yeniden_ornekle")
    c.add_argument("--sinif-sayisi", type=int, default=None,
                   help="Sadece ilk N sınıfı kullan (plandaki 50 kelimelik alt küme)")
    c.add_argument("--en-az-el-orani", type=float, default=0.0,
                   help="El bulunma oranı bu değerin altındaki videoları at")
    c.add_argument("--kendini-test", action="store_true")
    arg = c.parse_args()

    if arg.kendini_test:
        sys.exit(0 if kendini_test() else 1)
    if not arg.bolum:
        c.error("--bolum gerekli (ya da --kendini-test)")

    vk = AutslVeriKumesi(arg.bolum,
                         uzunluk=arg.uzunluk,
                         uzunluk_yontemi=arg.uzunluk_yontemi,
                         sinif_sayisi=arg.sinif_sayisi,
                         en_az_el_orani=arg.en_az_el_orani,
                         torch_dondur=False)
    vk.ozet()
    if len(vk):
        x, y = vk[0][:2]
        print(f"\n  örnek 0: şekil {x.shape}, etiket {y}, "
              f"değer aralığı {x.min():+.2f} .. {x.max():+.2f}")


if __name__ == "__main__":
    main()
