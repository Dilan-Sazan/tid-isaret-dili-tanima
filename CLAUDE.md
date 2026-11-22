# Proje: Derin Öğrenme ile Gerçek Zamanlı Türk İşaret Dili Tanıma Sistemi

## Amaç
Bilgisayar mühendisliği bitirme projesi (tek dönem, ~14 hafta). Web kamerasına yapılan
Türk İşaret Dili (TİD) kelime işaretlerini gerçek zamanlı tanıyıp ekrana yazıya çeviren sistem.

## Veri
- AUTSL veri seti (ChaLearn sürümü): 226 işaret, 43 kişi, kişi bağımsız bölünmüş
  (31 eğitim / 6 doğrulama / 6 test kişisi).
- Sadece RGB videoları kullanılacak (`signerX_sampleY_color.mp4`), derinlik verisi kullanılmayacak.
- Etiketler CSV dosyalarında: `signerX_sampleY, label` formatında.
- Veri yolu: `data/raw/` altında (train, val, test klasörleri).

## Yöntem
1. MediaPipe Holistic ile her videodan el, vücut ve yüz noktalarını çıkar, `.npy` olarak kaydet.
2. Koordinatları vücut merkezine ve omuz genişliğine göre normalize et.
3. Önce 50 kelimelik alt küme, sonra mümkünse 226 kelimenin tamamı.
4. İki model karşılaştırması: LSTM/GRU ve Transformer.
5. Veri artırma: döndürme, ölçekleme, hız değiştirme, aynalama.
6. Değerlendirme: kişi bağımsız test setinde doğruluk, top-5 doğruluk, karmaşıklık matrisi.
7. Gerçek zamanlı uygulama: OpenCV ile kamera, kayan pencere, Streamlit arayüzü.

## Teknolojiler
Python 3.10+, MediaPipe, OpenCV, NumPy, PyTorch, scikit-learn, Streamlit.
Ağır eğitimler Google Colab'da yapılabilir; kod hem yerelde hem Colab'da çalışmalı.

## Çalışma kuralları
- Ben öğrenciyim ve projeyi jüriye savunacağım. Her kod parçasını Türkçe açıkla,
  neden o yöntemi seçtiğini söyle.
- Kod içi yorumlar Türkçe olsun.
- Adım adım ilerle; bir adım bitip ben test etmeden sonrakine geçme.
- Büyük değişikliklerden önce ne yapacağını kısaca anlat.

## Klasör yapısı
```
data/raw/{train,val,test}/        AUTSL RGB videoları (depoya girmez)
data/processed/{train,val,test}/  MediaPipe nokta dizileri (.npy, depoya girmez)
data/labels/                      Etiket CSV dosyaları
src/                              Python modülleri (çıkarma, model, eğitim)
notebooks/                        Analiz ve deney defterleri
models/                           Eğitilmiş model ağırlıkları
app/                              Gerçek zamanlı Streamlit/OpenCV uygulaması
reports/                          Grafikler, karmaşıklık matrisi, rapor çıktıları
```

## Geliştirme ortamı (19 Kasım 2026 itibarıyla doğrulandı)
- Windows 11 Home SL (10.0.26200), 64 bit, 15,4 GB RAM, C:'de 269 GB boş alan.
- Python 3.12.10 (`C:\Users\pc\AppData\Local\Programs\Python\Python312`), pip 25.0.1.
- GPU: Intel Arc (tümleşik) — **CUDA yok**. Yerelde PyTorch sadece CPU ile çalışır,
  bu yüzden LSTM/Transformer eğitimleri Google Colab'da yapılacak. MediaPipe nokta
  çıkarma işi CPU'da yeterince hızlıdır, yerelde yapılabilir.
- Sanal ortam: `.venv/` (depoya girmez).

## Kritik ortam kararı: mediapipe 0.10.21'de kalıyoruz

Bu makinede **Windows 11 Akıllı Uygulama Denetimi (Smart App Control) açık**
(`HKLM\SYSTEM\CurrentControlSet\Control\CI\Policy` → `VerifiedAndReputablePolicyState = 1`).

- `mediapipe` 0.10.30 ve sonrası (1.2.3 dahil) **imzasız** `libmediapipe.dll`
  (66 MB) kullanıyor. Windows onu yüklemeyi reddediyor:
  `OSError [WinError 4551] Uygulama Denetimi ilkesi bu dosyayı engelledi`.
- `mediapipe==0.10.21` farklı bir ikili kullanıyor
  (`_framework_bindings.cp312-win_amd64.pyd`) ve **engellenmiyor** — test edildi.
- 0.10.21 ayrıca **hem eski `mp.solutions.holistic` hem de yeni Tasks API'yi**
  barındıran son sürüm. 0.10.30 ve sonrası eski arayüzü tamamen kaldırdı.
- Reddedilen alternatif: Akıllı Uygulama Denetimi'ni kapatmak. Windows 11'de bu
  ayar bir kez kapatılırsa **geri açılamaz** (sistemi yeniden kurmak gerekir);
  çalışan bir alternatif varken makinenin güvenliğini kalıcı olarak düşürmek mantıksız.

Sonuç: `mediapipe==0.10.21` ve onun zorunlu kıldığı `numpy<2`, `protobuf<5`
kısıtları. Tüm yığın numpy 1.26.4 üzerine kuruldu. Projede numpy 2'ye ihtiyaç yok.

**Kod yazarken:** eski `mp.solutions.holistic` API'si kullanılıyor (literatürdeki
örneklerin neredeyse tamamı bununla, `drawing_utils` hazır geliyor).
`pip install -U mediapipe` ÇALIŞTIRILMAMALI — ortamı bozar.

**Colab notu:** Colab'da numpy 2 varsayılan geldiği için `mediapipe==0.10.21`
kurulumu numpy'yi düşürür ve çalışma zamanının yeniden başlatılmasını ister.

**MediaPipe uyarıları:** C++ katmanı her başlatmada zararsız `W0000 ...` satırları
basar. `GLOG_minloglevel`, `TF_CPP_MIN_LOG_LEVEL` ve `absl.logging` ile
susturulamıyor (denendi); tek yol stderr'i işletim sistemi seviyesinde
yönlendirmek. `src/test_mediapipe.py --sessiz` bunu yapar.

## Ölçülen performans (CPU, 640x480, 200 kare)

| `model_complexity` | Hız | Yorum |
|---|---|---|
| 0 | 23,5 kare/sn | En hızlı, nokta isabeti daha kaba |
| 1 | 19,4 kare/sn | **Varsayılan.** Gerçek zamanlı uygulama için yeterli |
| 2 | 8,3 kare/sn | Gerçek zamanlı için yavaş; sadece toplu `.npy` üretiminde düşünülebilir |

Not: ölçüm sabit kareli bir test videosuyla yapıldı, yani takip algoritması için
en kolay durum. Gerçek videolarda bir miktar daha yavaş olacaktır.

## Veri kaynağı kararı (19 Kasım 2026)

AUTSL iki yerden alınabiliyor; ikisi de ölçüldü:

| Kaynak | İçerik | Boyut | Ölçülen hız | Süre |
|---|---|---|---|---|
| ChaLearn LAP (resmî) | RGB **+ derinlik**, bölünmüş, ZipCrypto şifreli | 22,66 GB | 0,19 MB/s | ~33 saat |
| Hugging Face `aipieces/AUTSL` → `AUTSL.zip` | **sadece RGB**, tek parça, şifresiz | 13,21 GB | 4,8–5,1 MB/s | ~45 dk |

**Ayna kullanılıyor**, ama körlemesine güvenilmedi. İndirmeden önce HTTP aralık
istekleriyle zip'in yalnızca dosya dizini (4,5 MB) okunup doğrulandı:
- train 28.142 / val 4.418 / test 3.742 = **36.302** video → resmî etiket
  CSV'leriyle birebir aynı
- **31 / 6 / 6 kişi**, bölümler arasında ortak kişi YOK (kişi bağımsızlık doğru)
- 43 imzacının tamamı var, `_depth.mp4` hiç yok, şifreleme yok
- Dört etiket CSV'si de arşivin içinde (`val_labels.csv` dahil)

Tezde **atıf resmî AUTSL makalesine** verilir; ayna yalnızca indirme hızı için.
Resmî adresler ve şifreler `src/veri_indir.py` başında kayıtlı (ChaLearn veri
sayfalarında yazan eski IP 158.109.8.102 artık yanıt vermiyor, alan adı çalışıyor).

**İndirme dersi:** Hugging Face'te 8 eş zamanlı bağlantı en hızlıydı (5,1 MB/s)
ama sunucu bağlantıları kesip 197 parçanın 114'ünü yarım bıraktı. Kritik incelik:
bağlantı yarıda kesilince Python'un `read()` fonksiyonu **hata fırlatmıyor, boş
dönüyor** — yarım veri sessizce "bitmiş" görünüyor. Bu yüzden her parçadan sonra
boyut denetimi, parça içi sürdürme ve artan beklemeli tekrar deneme şart.
Varsayılan 4 bağlantı (4,8 MB/s, kararlı).

## Gerçek zamanlı performans notu (kameradan ölçüldü)

- Penceresiz, sadece nokta çıkarma: **25 kare/sn**
- Pencere açık, iskelet çizimi ile: **15 kare/sn**

Önemli sonuç: AUTSL videoları **30 FPS**, canlı kamera ~15 FPS. Model 30 FPS'lik
dizilerle eğitilip 15 FPS'lik canlı veri görürse işaret yarı hızda görünür ve
tanıma bozulur. Gerçek zamanlı kısımda kare zamanına göre yeniden örnekleme
(ya da eğitimde hız artırma) ile çözülmeli. Bu, projenin atlanması kolay ama
sonucu doğrudan etkileyen ayrıntısı.

## Modelleme kararları ve ölçülen öğrenme hızı (22 Kasım 2026)

Üç model `src/modeller.py` içinde, **ortak iskelet** paylaşıyor:
`LayerNorm -> Linear(325->d) -> [GÖVDE] -> dikkat havuzlaması -> Dropout -> Linear(d->sınıf)`.
Sadece gövde değişiyor, böylece karşılaştırma mimariyi ölçüyor.

| Model | Parametre | Yapı |
|---|---|---|
| LSTM | 2.830.189 | d=256, 2 katman, çift yönlü |
| GRU | 2.172.781 | d=256, 2 katman, çift yönlü |
| Transformer | 2.777.965 | d=256, 5 katman, 8 kafa |

Transformer ilk denemede 1,3 milyon parametreyle (d=192, 4 katman) LSTM'in
yarısı kadardı. O haliyle kaybetseydi sebebi mimari mi küçüklük mü ayırt
edilemezdi; LSTM'e yakın olacak şekilde büyütüldü.

**Öğrenme hızı mimariye göre farklı olmak ZORUNDA — ölçüldü:**

| lr | Transformer (150 adım, 8 örnek ezberleme) |
|---|---|
| 3e-3 | kayıp 3,14 → **18,36 (IRAKSADI)**, doğruluk %62 |
| 1e-3 | kayıp → 0,000, doğruluk %100 |
| 5e-4 | kayıp → 0,000, doğruluk %100 |

LSTM ve GRU 3e-3'te sorunsuz ezberliyor. Tek bir öğrenme hızıyla üç modeli
eğitmek Transformer'ı haksız cezalandırır ve "Transformer daha kötü" sonucu
ayardan gelir. `modeller.ONERILEN_LR` sabiti bunu taşıyor:
LSTM/GRU 3e-3, Transformer 5e-4 (1e-3 kararlı bölgenin sınırında olduğu için
gerçek veride sınırda kalmamak adına 5e-4 seçildi).

**Dikkat havuzlaması** varsayılan: bir işaretin ayırt edici anı genelde dizinin
ortasında, başı ve sonu elin hazırlık/dinlenme konumu. Düz ortalama hazırlık
karelerini eşit ağırlıkla sayardı. Maliyeti d+1 parametre.

## Veri artırma: plandaki iki madde ölçümle elendi (22 Kasım 2026)

Plan "döndürme, ölçekleme, hız değiştirme, aynalama" diyordu. Her birinin
gerçekten etkili olup olmadığı gerçek bir val videosunda, **normalizasyon ve
48 kareye örnekleme sonrası** ölçüldü:

| Artırma | Ölçülen fark | Karar |
|---|---|---|
| aynalama | 2,48 | **uygulanıyor** |
| zaman bükmesi (düzgün olmayan) | 2,16 | **uygulanıyor** |
| parça düşürme | 0,75 | **uygulanıyor** (ek) |
| döndürme 12° | 0,72 | **uygulanıyor** |
| gürültü 0,02 | 0,08 | **uygulanıyor** (ek) |
| ölçekleme 1,5× | 7×10⁻⁷ | **elendi** |
| kaydırma | 5×10⁻⁷ | **elendi** |
| düzgün hız değişimi | 0,03* | **elendi** |

Ölçekleme ve kaydırma etkisiz, çünkü **normalizasyonun kendisi** konum ve ölçek
bilgisini zaten siliyor — aynı şeyi iki kez yapmak modele yeni bir şey
göstermez, sadece eğitimi yavaşlatır.

(*) Düzgün hız değişimi ham veride 0,12 fark veriyor ama bu farkın dörtte üçü
titrek veride iki kez ara değer hesaplamanın artefaktı; titreme giderilince
0,03'e düşüyor. Zaman bükmesi düzleştirmeden sonra da 2,18 kalıyor. Yani doğru
artırma "hızı değiştir" değil, **işaretin bir kısmını hızlandırıp bir kısmını
yavaşlatmak** — sabit uzunluğa örnekleme düzgün hız değişimini siliyor, düzgün
olmayan bükmeyi silmiyor.

**Ölçüme dayanan iki ek artırma:** kalite ölçümü el tespitinin kişiye göre
değiştiğini gösterdi (signer11 %97,9, signer16 %77,9). Model hiç görmediği bir
kişide daha gürültülü ve eksik tespitle karşılaşacak. `gürültü` ve
`parça düşürme` bunu taklit ediyor.

**Aynalamanın püf noktası:** görüntü aynalanınca fiziksel sol el sağ el
konumuna geçer. Sadece x'i çevirmek yetmez — sol/sağ el blokları yer
değiştirmek, vücut ve dudak noktaları simetri eşlerine göre yeniden
sıralanmak zorunda. Vücut eşlemesi MediaPipe nokta adlarından türetildi;
dudak eşlemesi için isim olmadığı için 9.182 gerçek kareden ortalama şekil
çıkarılıp optimal atama (Hungarian) ile hesaplandı. İkisi de "iki kez uygula
= birim" sınamasından geçti.

**Artırma YALNIZCA eğitim kümesine uygulanır.** `Subset` alttaki veri kümesi
nesnesini paylaştığı için bu kolayca sızabilecek, sessiz ve bütün sonuçları
geçersiz kılacak bir hata. `egit.py --sizinti-testi` bunu kalıcı olarak
sınıyor: doğrulama tekrar okumada değişmemeli, eğitim değişmeli.

## Gerçek zamanlı uygulama: ölçülen hız bütçesi (22 Kasım 2026)

`app/gercek_zamanli.py` yazıldı ve kamerayla ölçüldü. **Dikkat: ölçüm sırasında
nokta çıkarma işi 6 işçiyle çalışıyordu, yani bu değerler KÖTÜ SENARYO.**
Çıkarma bitince yeniden ölçülmeli.

| Aşama | Süre | Payı |
|---|---|---|
| MediaPipe | **124 ms/kare** | %85 |
| Kamera okuma | 8 ms/kare | %5 |
| Ön işleme | 6,5 ms/tahmin | — |
| Model (LSTM) | 61 ms/tahmin | — |
| **Genel** | **6,9 kare/sn** | |

**Darboğaz MediaPipe, model değil.** Boş makinede MediaPipe 40–66 ms ölçülmüştü
(15–25 kare/sn), yani çıkarma bittikten sonra ~12–15 kare/sn beklenir.

Model çıkarımı tek başına ölçüldüğünde (226 sınıf): **Transformer 15,4 ms,
LSTM 18,1 ms, GRU 34,5 ms.** Transformer'ın en hızlı olması beklenmedikti ama
sebebi açık: zaman ekseninde paralel çalışıyor, LSTM/GRU 48 adımı sırayla
işlemek zorunda. Doğruluklar yakın çıkarsa dağıtım için Transformer tercih
edilmeli.

Hız kaldıracı: `--karmasiklik 0` MediaPipe'ı ~%20 hızlandırıyor (ölçülmüştü).

### Üç tasarım kararı

**Pencere saniyeyle tanımlı, kare sayısıyla değil.** "Son 48 kare" deseydik
15 FPS'te 3,2 saniyelik, 30 FPS'te 1,6 saniyelik aralığa bakardık — aynı
işaret farklı hızda görünürdü. "Son 2 saniye" alınıp sabit 48 kareye
örnekleniyor; kamera kaç FPS verirse versin modele giden dizi eğitimdekiyle
aynı. 20/37/60/90 karelik pencerelerin hepsinin (48, 325) olduğu sınandı.

**Ön işleme eğitimle AYNI fonksiyonları kullanıyor,** kopyalanmış ikinci bir
uygulama yok. `--tutarlilik-testi` aynı girdiyi iki yoldan geçirip sonuçların
birebir aynı olduğunu kanıtlıyor (fark 0.00e+00). Bu, projenin en sinsi hatası
olabilirdi: hata mesajı vermez, program çalışır, model sadece hiç tanımaz.

**Hareket eşiği.** Kayan pencere her an bir sınıf üretir; kişi beklerken de
üretir ve ekranda rastgele kelimeler akar. El hareket enerjisi eşiğin
altındaysa "bekleniyor" yazılıyor. İlk ölçümde tam da bu yüzden SIFIR tahmin
yapıldı (kameranın karşısında işaret yapan kimse yoktu) — kapı doğru çalıştı.
Not: bu gerçek bir işaret sınırı belirleme (segmentasyon) çözümü değil, pratik
bir kapı; sürekli işaret dilinde segmentasyon ayrı bir problem ve kapsam dışı.

## Dizi uzunluğu 48'den 64'e çıkarıldı (22 Kasım 2026)

`src/veri_analizi.py` verdiğimiz bir kararın yanlış olduğunu gösterdi.

Uzunluğu 48 seçmiştim; gerekçem ilk beş videoda gördüğüm "ortalama ~48 kare"
gözlemiydi. Val bölümündeki **3.441 videonun tam dağılımı**: ortalama 59,7,
**ortanca 60**, yüzde 95'i 78, en uzun 114 kare.

| hedef | sıkışan video | en kötü sıkışma | gerilen (kayıpsız) |
|---|---|---|---|
| 48 (eski) | %81,2 | 2,38× | %17,1 |
| **64 (yeni)** | **%31,8** | **1,78×** | %63,8 |
| 80 | %3,7 | 1,43× | %95,8 |

64 seçildi çünkü ortancanın (60) hemen üstünde: videoların çoğunluğu artık
sıkıştırılmak yerine **geriliyor**. Fark önemli — gerilme gerçek kareler
arasına ara değer koyar, bilgi kaybetmez; sıkıştırma kaybeder. 80 daha da
güvenli olurdu ama videoların %96'sına uydurma kare eklemek ve hesabı
artırmak anlamına gelir, getirisi azalan.

Hız bu kararda belirleyici olmadı: model çıkarımı her hedefte 12–36 ms
aralığında, kare bütçesi ise 130 ms. (Hız ölçümleri çıkarma işi CPU'yu
doldurduğu için tutarsız çıktı ve karara katılmadı.)

**Not:** ölçüm val bölümüne dayanıyor. Train çıkarıldığında dağılım değişirse
`veri_analizi.py --bolum train` yine gösterecek.

## Ölçülen veri kalitesi (val, 3.441 video)

- El tespit oranı: ortalama **%94,7**, ortanca %100
- El oranı %50 altındaki video: **21 (%0,6)**
- Hiç el bulunamayan video: **0**
- Kare sayısı: ortalama 59,7 (7–114), süre ortalama 1,99 sn
- Sınıf dengesi: 226 işaret, örnek sayısı 7–17 (ortalama 15,1)
- En az örnekli işaretler: igne (7), agir (9), ayna (11)
