"""
İşaret tanıma modelleri: LSTM/GRU ve Transformer
================================================

Kullanım
--------
  # Her iki modeli sına (veri gerekmez, yapay girdiyle)
  .venv\\Scripts\\python src\\modeller.py --kendini-test

  # Mimarileri ve parametre sayılarını gör
  .venv\\Venv\\python src\\modeller.py --ozet --sinif 226

Kod içinden:
  from modeller import model_olustur
  model = model_olustur("lstm", oznitelik=325, sinif=226)
  cikti = model(x)            # x: (yigin, 48, 325) -> cikti: (yigin, 226)

Projedeki yeri
--------------
CLAUDE.md'de "iki model karşılaştırması: LSTM/GRU ve Transformer" yazıyor. Bu
karşılaştırmanın bir anlamı olması için iki modelin AYNI koşullarda yarışması
gerekiyor: aynı girdi, aynı çıkış katmanı, benzer parametre sayısı, aynı
düzenlileştirme. Aksi halde "Transformer daha iyi" dediğimizde bunun mimariden
mi yoksa birinin daha büyük olmasından mı kaynaklandığını bilemeyiz.

Bu yüzden iki model ortak bir iskelet paylaşıyor:

  girdi (yigin, T, 325)
    -> LayerNorm            : öznitelikleri aynı ölçeğe getirir
    -> Linear(325 -> d)     : ham koordinatları öğrenilen bir temsile taşır
    -> [GÖVDE: LSTM / GRU / Transformer]
    -> zaman ekseninde havuzlama
    -> Dropout -> Linear(d -> sınıf)

Sadece GÖVDE değişiyor. Karşılaştırma böylece mimariyi ölçüyor.

Girdideki LayerNorm neden şart?
-------------------------------
325 özniteliğin ölçekleri farklı: normalize koordinatlar kabaca -4 ile +2
arasında (omuz genişliği birimi), z ekseni başka bir ölçekte, varlık bayrakları
ise 0/1. Bunları ham haliyle vermek, ağırlıkların ilk adımlarda büyük ölçekli
özniteliklere aşırı tepki vermesine yol açar. LayerNorm bunu baştan düzeltir ve
iki model için de eşit zemin kurar.

Zaman ekseninde havuzlama
-------------------------
Dizinin tamamından tek bir sınıf üretmemiz lazım. Üç seçenek var:
  - son kare (LSTM'de klasik): dizinin sonuna aşırı bağımlı
  - ortalama: bütün karelere eşit ağırlık, basit ve sağlam
  - dikkat (attention) havuzlaması: hangi karelerin önemli olduğunu öğrenir

Varsayılan olarak **dikkat havuzlaması** seçildi; çünkü bir işaretin ayırt edici
anı genelde dizinin ortasında, başı ve sonu ise elin hazırlık/dinlenme konumu.
Ortalama bu hazırlık karelerini de eşit ağırlıkla sayar. Dikkat havuzlaması
sadece d+1 parametre ekliyor, maliyeti yok denecek kadar az.
`--havuzlama ortalama` ile karşılaştırma yapılabilir.
"""

from __future__ import annotations

import argparse
import math
import sys

if sys.stdout is not None:
    getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

import torch
import torch.nn as nn


# Mimari başına önerilen öğrenme hızı. ÖLÇÜLDÜ, tahmin değil:
# 8 örnekli bir yığını 150 adımda ezberletme denemesi (sabit tohum, AdamW):
#
#   lr      Transformer son kayıp   doğruluk
#   3e-3    18.358 (IRAKSADI)       %62
#   1e-3     0.000                  %100
#   5e-4     0.000                  %100
#   3e-4     0.000                  %100
#
# LSTM ve GRU 3e-3'te sorunsuz ezberliyor (kayıp 2,31 -> 0,000). Yani tek bir
# öğrenme hızıyla üç modeli eğitmek Transformer'ı haksız yere cezalandırırdı:
# "Transformer daha kötü" sonucu mimariden değil ayardan gelirdi.
#
# Transformer için 1e-3 yerine 5e-4 seçildi: 1e-3 kararlı bölgenin sınırında,
# gerçek veride (yapay yığından çok daha zor) sınırda kalmak risk.
ONERILEN_LR = {"lstm": 3e-3, "gru": 3e-3, "transformer": 5e-4}


# --------------------------------------------------------------- havuzlama

class DikkatHavuzu(nn.Module):
    """Zaman ekseninde ağırlıklı ortalama; ağırlıkları modelin kendisi öğrenir.

    Her kare için bir puan hesaplanır, puanlar softmax ile ağırlığa çevrilir ve
    kareler bu ağırlıklarla toplanır. Böylece model "işaretin ayırt edici anı
    şurası" diyebilir.
    """

    def __init__(self, boyut: int):
        super().__init__()
        self.puanlayici = nn.Linear(boyut, 1)

    def forward(self, x: torch.Tensor,
                maske: torch.Tensor | None = None) -> torch.Tensor:
        # x: (yigin, T, boyut)
        puan = self.puanlayici(x).squeeze(-1)              # (yigin, T)
        if maske is not None:
            # Dolgu karelerine -sonsuz puan: softmax onlara sıfır ağırlık verir
            puan = puan.masked_fill(maske < 0.5, float("-inf"))
        agirlik = torch.softmax(puan, dim=1).unsqueeze(-1)  # (yigin, T, 1)
        return (x * agirlik).sum(dim=1)                     # (yigin, boyut)


class OrtalamaHavuzu(nn.Module):
    """Zaman ekseninde düz ortalama (maske varsa sadece gerçek kareler)."""

    def forward(self, x: torch.Tensor,
                maske: torch.Tensor | None = None) -> torch.Tensor:
        if maske is None:
            return x.mean(dim=1)
        m = maske.unsqueeze(-1)
        return (x * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def havuz_olustur(ad: str, boyut: int) -> nn.Module:
    if ad == "dikkat":
        return DikkatHavuzu(boyut)
    if ad == "ortalama":
        return OrtalamaHavuzu()
    raise ValueError(f"bilinmeyen havuzlama: {ad}")


# --------------------------------------------------------------- ortak iskelet

class IsaretModeli(nn.Module):
    """İki mimarinin paylaştığı iskelet. Sadece `govde` farklı."""

    def __init__(self, oznitelik: int, sinif: int, d: int,
                 govde: nn.Module, govde_cikti: int,
                 havuzlama: str = "dikkat", dropout: float = 0.3):
        super().__init__()
        self.girdi_norm = nn.LayerNorm(oznitelik)
        self.giris = nn.Linear(oznitelik, d)
        self.govde = govde
        self.havuz = havuz_olustur(havuzlama, govde_cikti)
        self.dropout = nn.Dropout(dropout)
        self.cikis = nn.Linear(govde_cikti, sinif)

    def govdeyi_calistir(self, x: torch.Tensor,
                         maske: torch.Tensor | None) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, x: torch.Tensor,
                maske: torch.Tensor | None = None) -> torch.Tensor:
        # x: (yigin, T, oznitelik)
        x = self.girdi_norm(x)
        x = self.giris(x)
        x = self.govdeyi_calistir(x, maske)
        x = self.havuz(x, maske)
        return self.cikis(self.dropout(x))


class TekrarlayanModel(IsaretModeli):
    """LSTM ya da GRU gövdeli model.

    Çift yönlü (bidirectional) çalışıyor: izole işaret tanımada videonun
    tamamı elimizde, yani geleceği görmek sakıncalı değil. Bir işaretin
    başındaki el konumunun anlamı genelde sonunda ne olduğuna bağlı; tek yönlü
    ağ bu bilgiyi ilk karelerde kullanamaz.

    Gerçek zamanlı kullanımda da sorun olmuyor, çünkü kayan pencere içindeki
    diziyi bütün olarak sınıflandırıyoruz - pencere dolduktan sonra.
    """

    def __init__(self, oznitelik: int, sinif: int, *, d: int = 256,
                 katman: int = 2, hucre: str = "lstm",
                 cift_yonlu: bool = True, havuzlama: str = "dikkat",
                 dropout: float = 0.3):
        sinif_tipi = {"lstm": nn.LSTM, "gru": nn.GRU}[hucre]
        govde = sinif_tipi(
            input_size=d, hidden_size=d, num_layers=katman,
            batch_first=True, bidirectional=cift_yonlu,
            dropout=dropout if katman > 1 else 0.0,
        )
        super().__init__(oznitelik, sinif, d, govde,
                         govde_cikti=d * (2 if cift_yonlu else 1),
                         havuzlama=havuzlama, dropout=dropout)
        self.hucre = hucre

    def govdeyi_calistir(self, x, maske):
        cikti, _ = self.govde(x)
        return cikti


class KonumKodlamasi(nn.Module):
    """Transformer'a kare sırasını bildirir.

    Transformer'ın dikkat mekanizması sıradan bağımsızdır: kareleri karıştırsak
    aynı sonucu üretir. İşaret dilinde sıra her şeydir (el yukarıdan aşağı mı,
    aşağıdan yukarı mı?), bu yüzden konum bilgisi girdiye eklenmek zorunda.

    Sinüs/kosinüs tabanlı klasik kodlama kullanılıyor: parametre eklemiyor ve
    eğitimde görülmeyen uzunluklara da genelleniyor (bizde uzunluk sabit 48 ama
    ileride değiştirmek isteyebiliriz).
    """

    def __init__(self, d: int, en_fazla: int = 512):
        super().__init__()
        kodlama = torch.zeros(en_fazla, d)
        konum = torch.arange(en_fazla).unsqueeze(1).float()
        bolen = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        kodlama[:, 0::2] = torch.sin(konum * bolen)
        kodlama[:, 1::2] = torch.cos(konum * bolen[:kodlama[:, 1::2].shape[1]])
        self.register_buffer("kodlama", kodlama.unsqueeze(0))   # (1, en_fazla, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.kodlama[:, :x.size(1)]


class TransformerModel(IsaretModeli):
    """Transformer kodlayıcı gövdeli model."""

    def __init__(self, oznitelik: int, sinif: int, *, d: int = 256,
                 katman: int = 5, kafa: int = 8, ileri_besleme: int = 512,
                 havuzlama: str = "dikkat", dropout: float = 0.3):
        if d % kafa:
            raise ValueError(f"d ({d}) kafa sayısına ({kafa}) tam bölünmeli")
        kat = nn.TransformerEncoderLayer(
            d_model=d, nhead=kafa, dim_feedforward=ileri_besleme,
            dropout=dropout, batch_first=True,
            norm_first=True,          # katman normunu önce uygula: derin
                                      # Transformer'larda eğitimi belirgin
                                      # şekilde kararlı kılıyor
            activation="gelu",
        )
        # enable_nested_tensor=False: norm_first=True ile birlikte zaten
        # kullanılamıyor ve açık bırakmak her kurulumda uyarı basıyor.
        govde = nn.TransformerEncoder(kat, num_layers=katman,
                                      enable_nested_tensor=False)
        super().__init__(oznitelik, sinif, d, govde, govde_cikti=d,
                         havuzlama=havuzlama, dropout=dropout)
        self.konum = KonumKodlamasi(d)

    def govdeyi_calistir(self, x, maske):
        x = self.konum(x)
        # Dolgu kareleri dikkat hesabından çıkarılır
        dolgu_maskesi = (maske < 0.5) if maske is not None else None
        return self.govde(x, src_key_padding_mask=dolgu_maskesi)


# --------------------------------------------------------------- fabrika

def model_olustur(ad: str, *, oznitelik: int, sinif: int, **ek) -> IsaretModeli:
    """İsimle model üretir: 'lstm', 'gru', 'transformer'."""
    if ad in ("lstm", "gru"):
        return TekrarlayanModel(oznitelik, sinif, hucre=ad, **ek)
    if ad == "transformer":
        return TransformerModel(oznitelik, sinif, **ek)
    raise ValueError(f"bilinmeyen model: {ad}")


def parametre_sayisi(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# --------------------------------------------------------------- kendini test

def _yigin(yigin: int = 8, T: int = 48, F: int = 325):
    return torch.randn(yigin, T, F)


def _ileri_gecis_sinamasi(ad: str, sinif: int = 226) -> bool:
    model = model_olustur(ad, oznitelik=325, sinif=sinif)
    model.eval()
    x = _yigin()
    with torch.no_grad():
        y = model(x)
    sekil_tamam = y.shape == (8, sinif)
    sayi_tamam = torch.isfinite(y).all().item()

    # Maskeli çağrı da çalışmalı (doldur yöntemi kullanılırsa gerekiyor)
    maske = torch.ones(8, 48)
    maske[:, 30:] = 0.0
    with torch.no_grad():
        y2 = model(x, maske)
    maske_tamam = y2.shape == (8, sinif) and torch.isfinite(y2).all().item()

    print(f"  [{'TAMAM' if sekil_tamam and sayi_tamam else 'HATA'}] {ad:12s} "
          f"ileri geçiş: {tuple(y.shape)}, "
          f"parametre {parametre_sayisi(model):,}")
    print(f"  [{'TAMAM' if maske_tamam else 'HATA'}] {ad:12s} maskeli geçiş")
    return sekil_tamam and sayi_tamam and maske_tamam


def _ezberleme_sinamasi(ad: str, adim: int = 150) -> bool:
    """Tek küçük yığını EZBERLEYEBİLİYOR mu?

    Bir modelin en iyi hızlı sağlık testi bu: 8 örnekli sabit bir yığın
    verilip üzerinde defalarca eğitilir. Mimari doğru bağlanmışsa model bu
    yığını ezberler ve kayıp sıfıra yaklaşır. Kayıp düşmüyorsa bir yerde
    bağlantı kopuktur (gradyan akmıyor, çıkış katmanı yanlış, havuzlama
    bilgiyi yok ediyor...). Gerçek veriye geçmeden önce bunu görmek saatlerce
    boşa eğitimden kurtarır.
    """
    torch.manual_seed(0)
    model = model_olustur(ad, oznitelik=325, sinif=10)
    x = _yigin(yigin=8)
    y = torch.arange(8) % 10                      # sabit, uydurma etiketler
    kayip_fn = nn.CrossEntropyLoss()
    lr = ONERILEN_LR[ad]
    iyilestirici = torch.optim.AdamW(model.parameters(), lr=lr)

    def degerlendir() -> tuple[float, float]:
        """Kaybı ve doğruluğu DROPOUT KAPALI ölçer.

        İlk sürümde kayıp eğitim modunda (dropout %30 açık) ölçülüyordu ve
        Transformer %100 doğruluk almasına rağmen kayıp 1,57'de kalıyordu;
        sınama "başarısız" diyordu. Hata ölçümdeydi: dropout açıkken kayıp
        gürültülü ve yüksek çıkar, doğrulukla aynı şeyi anlatmaz. İki sayı da
        aynı koşulda (eval) ölçülünce karşılaştırılabilir oluyor.
        """
        model.eval()
        with torch.no_grad():
            c = model(x)
            k = kayip_fn(c, y).item()
            d = (c.argmax(1) == y).float().mean().item()
        model.train()
        return k, d

    ilk_kayip, _ = degerlendir()
    for _ in range(adim):
        iyilestirici.zero_grad()
        kayip_fn(model(x), y).backward()
        iyilestirici.step()
    son_kayip, dogruluk = degerlendir()

    # İki ölçüt: model yığını gerçekten ezberlemiş olmalı (doğruluk) ve
    # kayıp belirgin şekilde düşmüş olmalı (öğrenme gerçekleşti).
    tamam = dogruluk > 0.75 and son_kayip < ilk_kayip * 0.3
    print(f"  [{'TAMAM' if tamam else 'HATA'}] {ad:12s} ezberleme: "
          f"kayıp {ilk_kayip:.3f} -> {son_kayip:.3f}, "
          f"doğruluk %{dogruluk*100:.0f}  ({adim} adım, lr={lr:.0e})")
    return tamam


def _gradyan_sinamasi(ad: str) -> bool:
    """Her öğrenilebilir parametreye gradyan ulaşıyor mu?

    Kullanılmayan ya da kopmuş bir katman sessizce ölü kalır; kayıp yine düşer
    ama o katman hiç öğrenmez. Bu sınama onu yakalar.
    """
    model = model_olustur(ad, oznitelik=325, sinif=10)
    model.train()
    kayip = nn.CrossEntropyLoss()(model(_yigin()), torch.arange(8) % 10)
    kayip.backward()
    olu = [a for a, p in model.named_parameters()
           if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    tamam = not olu
    print(f"  [{'TAMAM' if tamam else 'HATA'}] {ad:12s} gradyan: "
          + ("bütün parametreler gradyan alıyor" if tamam
             else f"gradyan almayan {len(olu)} parametre: {olu[:3]}"))
    return tamam


def kendini_test() -> bool:
    print("=" * 70)
    print("MODEL KENDİNİ TESTİ")
    print("=" * 70)
    print(f"  torch {torch.__version__}, cihaz: "
          f"{'CUDA' if torch.cuda.is_available() else 'CPU'}\n")
    sonuc = []
    for ad in ("lstm", "gru", "transformer"):
        sonuc.append(_ileri_gecis_sinamasi(ad))
        sonuc.append(_gradyan_sinamasi(ad))
        sonuc.append(_ezberleme_sinamasi(ad))
        print()
    print("-" * 70)
    hepsi = all(sonuc)
    print("SONUÇ: " + ("tüm sınamalar geçti." if hepsi else "SINAMA BAŞARISIZ."))
    return hepsi


def ozet_yazdir(sinif: int, oznitelik: int = 325) -> None:
    print("=" * 70)
    print(f"MODELLER  (girdi {oznitelik} öznitelik, çıkış {sinif} sınıf)")
    print("=" * 70)
    print(f"{'model':14s} {'parametre':>12s}  {'MB':>6s}  yapı")
    print("-" * 70)
    for ad, ek in (("lstm", {}), ("gru", {}), ("transformer", {})):
        m = model_olustur(ad, oznitelik=oznitelik, sinif=sinif, **ek)
        n = parametre_sayisi(m)
        if ad == "transformer":
            yapi = (f"d={m.giris.out_features}, {len(m.govde.layers)} katman, "
                    f"{m.govde.layers[0].self_attn.num_heads} kafa")
        else:
            yapi = (f"d={m.govde.hidden_size}, {m.govde.num_layers} katman, "
                    f"{'çift' if m.govde.bidirectional else 'tek'} yönlü")
        print(f"{ad:14s} {n:>12,}  {n*4/1048576:>6.1f}  {yapi}")
    print("-" * 70)
    print("Boyutlandırma gerekçesi:")
    print("  LSTM ve GRU aynı gizli boyutu (d=256) paylaşıyor. Hücre")
    print("  karşılaştırmasının standardı bu; GRU'nun daha az parametresi")
    print("  olması mimarisinin doğal sonucu (3 kapı yerine 4).")
    print("  Transformer ise LSTM'in parametre sayısına YAKIN olacak şekilde")
    print("  ayarlandı (d=256, 5 katman). İlk denemede 1,3 milyon parametreyle")
    print("  LSTM'in yarısı kadardı; o haliyle kaybetseydi sebebi mimari mi")
    print("  yoksa küçüklük mü ayırt edilemezdi.")


def main() -> None:
    c = argparse.ArgumentParser(description="İşaret tanıma modelleri")
    c.add_argument("--kendini-test", action="store_true")
    c.add_argument("--ozet", action="store_true")
    c.add_argument("--sinif", type=int, default=226)
    arg = c.parse_args()

    if arg.ozet:
        ozet_yazdir(arg.sinif)
        return
    if arg.kendini_test:
        sys.exit(0 if kendini_test() else 1)
    c.print_help()


if __name__ == "__main__":
    main()
