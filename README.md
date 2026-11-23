# Derin Öğrenme ile Gerçek Zamanlı Türk İşaret Dili Tanıma Sistemi

Web kamerasına yapılan Türk İşaret Dili (TİD) kelime işaretlerini gerçek zamanlı
tanıyıp yazıya çeviren sistem. Bilgisayar mühendisliği bitirme projesi.

Yöntem, video karelerini doğrudan sınıflandırmak yerine **iskelet noktaları**
üzerinden çalışır: MediaPipe her kareden el, vücut ve dudak noktalarını çıkarır,
model bu sayı dizilerini sınıflandırır. Videolar yerine koordinatlarla çalışmak
veriyi 13 GB'tan ~2,3 GB'a indirir, modeli küçültür ve CPU'da gerçek zamanlı
çalışmayı mümkün kılar.

---

## Hızlı başlangıç

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

:: 1. Veriyi indir (13,2 GB, ~45 dk) ve dogrula
.venv\Scripts\python src\veri_indir.py

:: 2. Noktalari cikar (uzun is; bagimsiz surec olarak baslat)
schtasks /Run /TN TID_nokta_cikar
::    ya da dogrudan:
.venv\Scripts\python src\nokta_cikar.py --bolum hepsi --isci 6

:: 3. Veriyi incele
.venv\Scripts\python src\veri_analizi.py --bolum val

:: 4. Egit
.venv\Scripts\python src\egit.py --model lstm --sinif-sayisi 50 --artirma

:: 5. Degerlendir
.venv\Scripts\python src\degerlendir.py --model models\lstm_50sinif_en_iyi.pt --bolum test

:: 6. Gercek zamanli calistir
.venv\Scripts\python app\gercek_zamanli.py --model models\lstm_50sinif_en_iyi.pt
```

Her modülün kendini sınaması var ve çoğu veri olmadan da çalışır:

```bat
.venv\Scripts\python src\nokta_cikar.py  --kendini-test
.venv\Scripts\python src\veri_kumesi.py  --kendini-test
.venv\Scripts\python src\artirma.py      --kendini-test
.venv\Scripts\python src\modeller.py     --kendini-test
.venv\Scripts\python src\egit.py         --sizinti-testi
.venv\Scripts\python app\gercek_zamanli.py --tutarlilik-testi
```

---

## Veri

**AUTSL** (Ankara Üniversitesi Türk İşaret Dili veri seti, ChaLearn sürümü).
Yalnızca RGB videolar kullanılır, derinlik verisi kullanılmaz.

| Bölüm | Video | Kişi |
|---|---|---|
| train | 28.142 | 31 |
| val | 4.418 | 6 |
| test | 3.742 | 6 |
| **toplam** | **36.302** | **43** |

226 işaret. **Bölünme kişi bağımsızdır**: hiçbir kişi iki bölümde birden yok
(doğrulandı). Bu, projenin temel iddiasının ön koşulu — model kişiyi değil
işareti tanımak zorunda.

`src/veri_indir.py` veriyi Hugging Face aynasından indirir (13,21 GB, sadece
RGB, şifresiz), çünkü resmî ChaLearn sunucusu ölçülen 0,19 MB/s ile ~33 saat
sürüyor ve derinlik videolarını da içeriyor. **Ayna körlemesine kabul
edilmedi**: indirmeden önce HTTP aralık istekleriyle arşivin yalnızca dosya
dizini (4,5 MB) okunup içerik doğrulandı; ayrıca aynanın etiketleri resmî
ChaLearn'in şifreli arşiviyle **aynı SHA-256'ya** sahip çıktı.

> Tezde atıf resmî AUTSL makalesine verilir; ayna yalnızca indirme hızı içindir.

---

## Boru hattı

```
video (512x512, 30 FPS)
  -> MediaPipe Holistic        115 nokta/kare (33 vucut + 42 el + 40 dudak)
  -> .npy  (T, 115, 3)         eksik nokta = NaN
  -> normalizasyon             vucut merkezi + omuz genisligi
  -> NaN doldurma + varlik bayraklari
  -> 64 kareye yeniden ornekleme
  -> (64, 325) tensor          -> LSTM / GRU / Transformer -> sinif
```

| Dosya | Görevi |
|---|---|
| `src/veri_indir.py` | İndirme, açma, doğrulama |
| `src/nokta_cikar.py` | MediaPipe ile nokta çıkarma (çoklu işlem) |
| `src/kalite_olc.py` | `.npy`'lerden veri kalitesi ölçümü |
| `src/veri_analizi.py` | EDA ve parametre kararlarının sınanması |
| `src/veri_kumesi.py` | PyTorch veri kümesi |
| `src/artirma.py` | Veri artırma |
| `src/modeller.py` | LSTM / GRU / Transformer |
| `src/egit.py` | Eğitim döngüsü |
| `src/degerlendir.py` | Değerlendirme ve raporlar |
| `app/gercek_zamanli.py` | Kamera uygulaması |
| `src/test_mediapipe.py` | MediaPipe kurulum testi |

---

## Ölçülen bulgular

Kararların çoğu tahminle değil ölçümle verildi. Ayrıntılar `CLAUDE.md` ve
commit mesajlarında.

**Veri kalitesi (val, 3.441 video).** El tespit oranı ortalama %94,7, ortanca
%100; %50 altındaki video %0,6; hiç el bulunamayan video yok. Ama oran
**kişiye göre ciddi değişiyor**: signer11 %97,9, signer16 %77,9. Kişi bağımsız
testte başarı düşerse sebeplerinden biri bu olabilir — `degerlendir.py`
doğruluk ile tespit kalitesi arasındaki ilişkiyi hesaplıyor.

**Dizi uzunluğu 48 değil 64.** İlk seçim 48'di ve videoların %81'ini
sıkıştırıyordu (en kötü 2,38×). Tam dağılımın ortancası 60 kare çıktı; 64'te
sıkışan oran %32'ye, en kötü sıkışma 1,78×'e iniyor. Gerilme bilgi kaybetmez,
sıkıştırma kaybeder.

**Veri artırmada plandaki iki madde elendi.** Ölçekleme (fark 7×10⁻⁷) ve
kaydırma (5×10⁻⁷) **etkisiz**, çünkü normalizasyonun kendisi konum ve ölçek
bilgisini zaten siliyor. Düzgün hız değişimi de sabit uzunluğa örnekleme
yüzünden etkisiz; yerine **düzgün olmayan zaman bükmesi** kullanılıyor.
Uygulananlar: aynalama (2,48), zaman bükmesi (2,16), parça düşürme (0,75),
döndürme (0,72), gürültü (0,08).

**Öğrenme hızı mimariye göre farklı olmak zorunda.** Transformer `lr=3e-3`'te
ıraksıyor (kayıp 3,14 → 18,36), LSTM/GRU aynı hızda sorunsuz ezberliyor.
`modeller.ONERILEN_LR`: LSTM/GRU 3e-3, Transformer 5e-4.

**Gerçek zamanlı darboğaz MediaPipe, model değil.** MediaPipe 40–66 ms/kare;
model çıkarımı 226 sınıfta Transformer 15,4 ms, LSTM 18,1 ms, GRU 34,5 ms.
Transformer en hızlı çünkü zaman ekseninde paralel çalışıyor, LSTM/GRU adımları
sırayla işliyor.

---

## Ortam kısıtları

**`mediapipe==0.10.21` sabit, yükseltilmemeli.** 0.10.30 ve sonrası imzasız
`libmediapipe.dll` kullanıyor ve Windows 11'in Akıllı Uygulama Denetimi onu
engelliyor (`OSError [WinError 4551]`). 0.10.21 ayrıca eski
`mp.solutions.holistic` arayüzünü barındıran son sürüm. Bu kısıt `numpy<2` ve
`protobuf<5` gerektiriyor; tüm yığın buna göre kuruldu.

**Nokta çıkarma `pythonw.exe` ile çalıştırılmalı.** İş 14+ saat sürüyor ve
konsola bağlı çalıştırıldığında beş kez konsol sinyaliyle öldü
(`0xC000013A = STATUS_CONTROL_C_EXIT`). Konsolu olmayan sürece konsol sinyali
gönderilemiyor. `nokta_cikar_baslat.bat` ve `TID_nokta_cikar` zamanlanmış
görevi bunu yapıyor.

**Bellek, işçi sayısını sınırlar.** 15,4 GB RAM'de 6 işçi uygun. 8 ve 12 işçi
denendi: sistem takasa düşüyor ve hız 0,7'den 0,1 video/sn'ye **çöküyor**.
Daha fazla işçi daha hızlı değil, daha yavaş.

---

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `data/raw/{train,val,test}/` | AUTSL RGB videoları (depoya girmez) |
| `data/processed/{train,val,test}/` | Nokta dizileri `.npy` (depoya girmez) |
| `data/labels/` | Etiket CSV'leri ve 226 işaretin TR/EN listesi |
| `src/` | Python modülleri |
| `app/` | Gerçek zamanlı uygulama |
| `models/` | Eğitilmiş model ağırlıkları |
| `reports/` | Grafikler, karmaşıklık matrisleri, ölçüm raporları |
| `notebooks/` | Analiz defterleri |

---

## Durum

Boru hattının tamamı yazılı ve her parçanın kendini sınaması geçiyor. Nokta
çıkarma sürüyor; eğitim ve değerlendirme sonuçları veri tamamlandığında
eklenecek.
