# Tez iskeleti — Derin Öğrenme ile Gerçek Zamanlı Türk İşaret Dili Tanıma

Bu dosya tezin **içerik planı**: her bölümde ne anlatılacak, hangi sayı ve
bulgu nereden geliyor, hangi şekil ve tablo hangi dosyadan alınacak. Metnin
kendisini sen yazacaksın; buradaki maddeler o metnin malzemesi.

Bütün sayılar ölçülmüş sonuçlardır (kaynak dosyalar parantez içinde). Bölüm
numaraları öneridir; üniversitenin tez yazım kılavuzundaki sıra ve başlıklar
önceliklidir.

**İşaretler:** 📊 tablo · 🖼️ şekil · ⚠️ henüz üretilmedi (bkz. sondaki liste) ·
❓ jürinin sorabileceği soru

---

## Ön kısım

- **Özet / Abstract** (~250 kelime, en son yazılır). İçermesi gerekenler:
  problem (işitme engelli bireylerin hastanede iletişimi), yöntem (MediaPipe
  iskelet noktaları + Transformer), veri (AUTSL, 226 işaret, 43 kişi, kişi
  bağımsız), ana sonuç (**42 kelimelik hastane setinde kişi bağımsız test
  %92,37**, 50 kelimede %92,16, 226 kelimede Transformer %91,39, LSTM %79,18), uygulama
  (Streamlit, CPU'da 15–20 kare/sn).
- **Anahtar kelimeler:** Türk İşaret Dili, işaret dili tanıma, MediaPipe,
  Transformer, LSTM, kişi bağımsız değerlendirme, gerçek zamanlı.

---

## 1. Giriş

**Amaç:** problemi ve neden önemli olduğunu anlatmak; katkıları listelemek.

- İşitme engelli bireylerin sağlık hizmetlerine erişimde iletişim sorunu;
  hastane personelinin çoğu TİD bilmiyor. (Türkiye'deki işitme engelli
  nüfusu ve TİD tercümanı sayısı için **resmî bir kaynak bul ve atıf ver**;
  burada sayı uydurmuyorum.)
- Hedef: web kamerasıyla, ek donanım olmadan, CPU'da çalışan izole kelime
  tanıma sistemi.
- **Katkılar** (tezin en önemli paragrafı):
  1. Üç dizi modelinin (LSTM, GRU, Transformer) **aynı iskelet ve benzer
     parametre sayısıyla** adil karşılaştırması.
  2. **Kişi bağımsız** değerlendirme (test kişileri eğitimde hiç yok).
  3. Ölçüme dayalı ön işleme ve veri artırma kararları (ör. ölçekleme ve
     kaydırma artırmasının neden etkisiz olduğunun gösterilmesi).
  4. Hastane iletişimine odaklanan 42 kelimelik alt küme ve gerçek zamanlı
     Streamlit uygulaması (sesli okuma dahil).
  5. Test seti ile canlı kullanım arasındaki farkın **ölçülerek** açıklanması
     (kadraj, el tespiti, ters el).
- Tezin organizasyonu (bölümlerin bir cümlelik özeti).

❓ "Neden izole kelime, neden cümle değil?" → Sürekli işaret dilinde işaret
sınırlarını bulmak ayrı ve zor bir problem; veri seti de izole kelime.

---

## 2. Literatür

**Amaç:** işaret dili tanımada yaklaşımları sınıflandırmak ve bu çalışmanın
nereye oturduğunu göstermek.

- **Girdi türüne göre:** ham RGB video (3B CNN, I3D vb.), derinlik/çok
  kipli, **iskelet noktaları** (bu çalışma). İskelet yaklaşımının avantajı:
  veri boyutu (13 GB → 2,3 GB), arka plan ve kıyafetten bağımsızlık, CPU'da
  gerçek zamanlılık. Dezavantajı: nokta çıkarıcının hatalarına bağımlılık.
- **Dizi modelleri:** RNN/LSTM/GRU, Transformer.
- **Türk İşaret Dili:** AUTSL veri seti ve makaledeki temel yöntemler.
  Makalede bildirilen sonuçları **makaleden okuyarak** aktar ve kendi
  sonuçlarınla karşılaştırırken girdinin farklı olduğunu (RGB / RGB-D /
  iskelet) belirt; doğrudan karşılaştırılabilir olmayabilir.
- **Araştırman gereken:** AUTSL üzerinde iskelet tabanlı çalışmalar,
  ChaLearn 2021 LAP yarışmasının raporu (AUTSL bu yarışmada kullanıldı).

❓ "Literatürdeki en iyi sonuçtan neden düşük?" → Hazırlıklı ol: sadece RGB'den
çıkarılan noktalar, derinlik yok, ensemble yok, CPU hedefli küçük model.

---

## 3. Veri seti

**Amaç:** AUTSL'yi ve veri kalitesini tanıtmak.

- AUTSL (ChaLearn sürümü): 226 işaret, 43 kişi, kişi bağımsız resmî bölünme.
  Sadece RGB kullanıldı.
- 📊 **Tablo 3.1 — Bölünme:** eğitim 28.142 video / 31 kişi, doğrulama 4.418 /
  6, test 3.742 / 6; toplam 36.302. Ortak kişi yok (`notebooks/colab_egitim.ipynb`
  veri doğrulama hücresi). (README "Veri" tablosu)
- Sınıf dengesi: sınıf başına 90–127 örnek (train).
- **Video uzunluğu:** ortanca 61 kare (train), %5–%95 aralığı 46–81.
  🖼️ **Şekil 3.1** `reports/veri_analizi_train.png` (+ `veri_analizi_train.json`).
- **Veri kalitesi:** el tespit oranı ortalama %96,3 (train), kişiye göre
  değişiyor (val'de signer11 %97,9, signer16 %77,9).
  (`data/processed/train_kalite_turetilmis.csv`)
- **Hastane iletişim seti:** 42 kelime, 6 kategori.
  📊 **Tablo 3.2** `data/labels/hastane_seti.csv`. Seçim gerekçesi; "saat"in
  neden çıkarıldığı (226 kelimede %29 "doktor" sanılıyor).
  **Kısıt:** "ağrı" ve vücut kısımları AUTSL'de yok.

❓ "Neden derinlik kullanmadınız?" → Hedef sıradan web kamerası.

---

## 4. Yöntem

**Amaç:** boru hattının her adımını ve **neden** öyle yapıldığını anlatmak.

🖼️ ⚠️ **Şekil 4.1 — Boru hattı diyagramı:** video → MediaPipe Holistic →
115 nokta × 3 → normalizasyon → NaN doldurma → bacakları at → varlık
bayrakları → 64 kareye yeniden örnekleme → model → sınıf.

### 4.1 Nokta çıkarma
- MediaPipe Holistic 0.10.21, karmaşıklık 1. Kare başına **115 nokta**:
  vücut 33, sol el 21, sağ el 21, dudak 40 (yüzün 468 noktasından sadece
  dudak; ağız hareketi bazı işaretlerde ayırt edici).
- Eksik noktalar NaN olarak saklanıyor (bilinçli).
- Sürüm kısıtı (Windows Akıllı Uygulama Denetimi) — "Ortam" ekine
  konabilir.

### 4.2 Normalizasyon
- Omuz ortası merkeze, omuz genişliği ölçeğe; videonun **ortancası** ile.
  Neden: kişinin kameraya uzaklığı ve konumu modeli yanıltmasın (kişi
  bağımsızlığın ön koşulu).

### 4.3 Öznitelikler
- Bacak noktaları atılıyor (görüntü dışında, gürültü). Kare başına 325 sayı
  (107 nokta × 3 + 4 varlık bayrağı: gövde/sol el/sağ el/yüz bulundu mu).
- Varlık bayrakları NaN doldurmadan **önce** çıkarılıyor; modelin "el yok"
  bilgisini görmesi için.

### 4.4 Dizi uzunluğu
- 64 kare, doğrusal ara değerle yeniden örnekleme. **48'den 64'e çıkarıldı:**
  48'de videoların %81'i sıkışıyordu (en kötü 2,38×); 64'te %32 (en kötü
  1,78×). Train'de doğrulandı (yalnız 7 video 2× üstü sıkışıyor).
  📊 Tablo: CLAUDE.md "Dizi uzunluğu" bölümü.

### 4.5 Veri artırma
- 📊 **Tablo 4.1 — Artırmaların ölçülen etkisi** (CLAUDE.md "Veri artırma"):
  aynalama 2,48, zaman bükmesi 2,16, parça düşürme 0,75, döndürme 0,72,
  gürültü 0,08 → uygulandı; **ölçekleme 7×10⁻⁷, kaydırma 5×10⁻⁷, düzgün hız
  0,03 → elendi** (normalizasyon ve sabit uzunluk bu bilgiyi zaten siliyor).
  Bu, tezin özgün ve savunulabilir bir bulgusu.
- Aynalamada sol/sağ el bloklarının ve simetrik noktaların yer değiştirmesi
  (sadece x'i çevirmek yanlış olurdu).

### 4.6 Modeller
- 📊 **Tablo 4.2** — ortak iskelet: `LayerNorm → Linear(325→256) → gövde →
  dikkat havuzlaması → Dropout → Linear(256→sınıf)`.
  LSTM 2,83 M (2 katman, çift yönlü), GRU 2,17 M, Transformer 2,78 M
  (5 katman, 8 kafa). Parametre sayıları **bilerek yakın**: karşılaştırma
  mimariyi ölçsün, büyüklüğü değil.
- Dikkat havuzlaması neden: işaretin ayırt edici anı ortada, baş ve son
  hazırlık/dinlenme.
- 🖼️ ⚠️ Şekil 4.2 — model mimarisi şeması.

### 4.7 Eğitim
- AdamW, ağırlık cezası 1e-4, etiket yumuşatma 0,1, dropout 0,3, yığın 64,
  ReduceLROnPlateau, erken durdurma (sabır 8).
- **Öğrenme hızı mimariye göre:** Transformer 3e-3'te ıraksadı (kayıp
  3,14 → 18,36); LSTM/GRU 3e-3, Transformer 5e-4. 📊 CLAUDE.md tablosu.
  Tek bir lr ile karşılaştırma Transformer'ı haksız cezalandırırdı.
- Donanım: Colab T4 (50 ve 226 kelime), yerel CPU (hastane seti, ~80 dk).

❓ "Neden 64 kare?", "Neden bu artırmalar?", "Neden Transformer'a farklı lr?"
→ Üçünün de cevabı ölçüm tablosu. Bu bölüm jürinin en çok soru soracağı yer.

---

## 5. Deneyler ve sonuçlar

**Amaç:** sonuçları tablolarla vermek ve yorumlamak.

- **Değerlendirme protokolü:** model seçimi doğrulama setinde, rapor test
  setinde (6 görülmemiş kişi). Ölçütler: doğruluk, ilk-5, makro F1,
  karmaşıklık matrisi, kişi bazında doğruluk.
- 📊 **Tablo 5.1 — Model karşılaştırması** (README "Sonuçlar"):

  | Model | Kelime | Doğrulama | Test | İlk-5 | Makro F1 |
  |---|---|---|---|---|---|
  | Transformer | 50 | %94,97 | %92,16 | %99,28 | 0,920 |
  | GRU | 50 | %89,13 | – | – | – |
  | LSTM | 50 | %88,62 | %86,01 | %99,03 | 0,861 |
  | LSTM (artırmasız) | 50 | %87,90 | – | – | – |
  | Transformer | 226 | %91,44 | %91,39 | %98,66 | 0,912 |
  | LSTM | 226 | %79,54 | %79,18 | %96,39 | 0,790 |
  | Transformer (hastane) | 42 | %92,98 | %92,37 | %98,85 | 0,923 |

- **Yorumlar:**
  - Transformer LSTM'den 6 puan iyi (50 kelime test), 226 kelimede **12 puan**
    (%91,39 / %79,18): kelime arttıkça fark büyüyor. Aynı zamanda en hızlı.
  - Artırmanın katkısı +0,7 puan (doğrulama).
  - Doğrulama–test farkı küçük (ör. 226'da %79,54 / %79,18): genelleme iyi.
  - 226 kelimede en çok karışanlar anlamca/biçimce yakın çiftler:
    görmek→bakmak, ağır→hafif, çekiç→acele, dakika→doktor.
    (`reports/lstm_226sinif_test_en_karisan.csv`) 63 kelime F1 ≥ 0,9.
  - **Hatanın kaynağı:** doğruluk ile kişinin el tespit oranı arasında anlamlı
    ilişki yok (r = 0,37 / 0,48 / −0,06; yalnız 6 kişi, p > 0,3). Hatalar
    nokta çıkarmadan değil benzer işaretlerden. **Dikkat:** 6 kişiyle
    korelasyon zayıf bir kanıt; tezde öyle yaz.
- 📊 Tablo 5.2 — kişi bazında doğruluk (`reports/*_test_kisi_bazinda.csv`);
  signer14 bütün modellerde zayıf.
- 📊 Tablo 5.3 — hastane setinde en iyi/en kötü kelimeler
  (`reports/transformer_42sinif_hastane_test_sinif_bazinda.csv`): yorgun,
  yatak, yastık, tuvalet, kaza F1 1,00; ben 0,71, ilaç 0,72.
- 🖼️ **Şekil 5.1–5.3 — Karmaşıklık matrisleri:**
  `reports/transformer_50sinif_test_karmasiklik.png`,
  `reports/lstm_226sinif_test_karmasiklik.png`,
  `reports/transformer_42sinif_hastane_test_karmasiklik.png`.
- 🖼️ ⚠️ **Şekil 5.4 — Öğrenme eğrileri** (devir–doğruluk, üç model aynı
  grafikte): veri `reports/*_gecmis.csv`, grafik henüz yok.

❓ "Fark neden 226 kelimede büyüyor?" → Hazırlıklı ol: sınıf arttıkça benzer
işaret çiftleri artıyor; dikkat mekanizması dizinin her karesini birbiriyle
karşılaştırabiliyor. Bu bir yorum, ayrıca sınanmadı; öyle söyle.

---

## 6. Gerçek zamanlı uygulama

**Amaç:** sistemi ve **canlı kullanımda öğrenilenleri** anlatmak. Bu bölüm
projeyi sıradan bir sınıflandırma çalışmasından ayırıyor.

- Mimari: Streamlit arayüzü + `KesitTanici` çekirdeği; eğitimle **aynı ön
  işleme fonksiyonları** (tutarlılık testi farkı 0).
- 🖼️ ⚠️ Şekil 6.1 — uygulamanın ekran görüntüleri (Canlı tanıma, Kelimeler,
  Sonuçlar sekmeleri).
- **Canlı yolun doğrulanması:** 📊 Tablo 6.1 — test videoları uygulamanın
  kendi koduyla: Transformer 50 → %90,0 (resmî %92,16), hastane → %92,0
  (resmî %92,37).
- **İşaret kesiti yaklaşımı:** kayan pencerenin sorunu (işaretin yarısı,
  geçişler); el kalkınca kayıt, inince ya da 0,7 sn durgunlukta tek tahmin.
- **Canlı denemeden ölçülen bulgular** (README "Gerçek zamanlı uygulama"):
  1. Aynalanmamış girdi: %86 → %90.
  2. Kadraj: yakın oturunca sol el %16, sağ el %52 bulundu (AUTSL %85–95).
  3. Ters el: ayna ortalaması test %92,37 → %92,66; kullanıcının "tuvalet"i
     2/6 → 4/6.
  4. Boştaki el: görünmeyince "ben" → "kötü"; görününce 6/6 birinci tahmin.
  5. Kullanıcıda güvenilir: hasta, hayır, evet, ben, yardım; güvenilir
     olmayan: tuvalet, doktor.
- 📊 Tablo 6.2 — hız bütçesi: MediaPipe 40–55 ms/kare (darboğaz), model
  6–7 ms, ön işleme 1,6 ms; 15–20 kare/sn (laptop CPU).
- Mühendislik sorunları (kısa, ek olabilir): pilde Windows EcoQoS (FPS 18 → 2),
  Streamlit 1.60 medya hatası.

❓ "Test %92 ama canlıda neden düşük?" → Bu bölümün tamamı bu sorunun cevabı.
Dürüstçe ve ölçümle anlat; jüri bunu takdir eder.

---

## 7. Tartışma ve kısıtlar

- Veri seti kısıtı: 31 eğitim kişisi; kayıt koşulları (uzaklık, açı, ışık)
  tek tip → yeni kullanıcı/kamera koşulunda düşüş.
- Kelime dağarcığı: ağrı ve vücut kısımları yok; hastane senaryosu için kritik
  eksik.
- İzole kelime: cümle/dilbilgisi yok; kelime dizisi "cümle" değil.
- Nokta çıkarıcıya bağımlılık: el yüze yakınken ya da küçükken kayboluyor.
- Değerlendirme: 6 test kişisi; kişi bazında istatistik zayıf.

---

## 8. Sonuç ve gelecek çalışmalar

- Özet sonuçlar (Tablo 5.1'in en önemli üç satırı).
- Gelecek çalışmalar:
  - Kişiye uyarlama (kullanıcının her kelimeden 5–10 örneğiyle ince ayar).
  - Ağrı/vücut kısmı işaretleri için veri toplama.
  - Daha büyük modeller, derinlik.
  - Sürekli işaret dili (segmentasyon).
  - Mobil cihaz.

---

## Kaynaklar (başlangıç listesi — hepsini kendin doğrula)

Bunlar var olduğundan emin olduğum temel çalışmalar; künye bilgilerini
(yıl, sayfa, DOI) **asıl yayından kontrol et**, tez kılavuzunun biçimine göre
yaz.

- Sincan, O. M., & Keles, H. Y. — AUTSL: A Large Scale Multi-Modal Turkish
  Sign Language Dataset and Baseline Methods (IEEE Access, 2020).
- Hochreiter, S., & Schmidhuber, J. — Long Short-Term Memory (1997).
- Cho, K. ve ark. — GRU'yu tanıtan çalışma (2014).
- Vaswani, A. ve ark. — Attention Is All You Need (2017).
- MediaPipe: Lugaresi, C. ve ark. — MediaPipe: A Framework for Building
  Perception Pipelines (2019); MediaPipe Holistic için Google'ın resmî
  belgesi.
- Loshchilov & Hutter — AdamW (Decoupled Weight Decay Regularization).
- Szegedy ve ark. — etiket yumuşatma (Inception-v3 çalışması).

---

## Ekler (öneri)

- Ek A: ortam ve sürüm kısıtları (README "Ortam kısıtları").
- Ek B: hastane seti kelime listesi (tam tablo).
- Ek C: kurulum ve çalıştırma (README "Hızlı başlangıç").

---

## Henüz üretilmemiş şekiller (⚠️)

| Şekil | Nasıl | Durum |
|---|---|---|
| 4.1 Boru hattı diyagramı | çizim | yok |
| 4.2 Model mimarisi | çizim | yok |
| 5.4 Öğrenme eğrileri | `reports/*_gecmis.csv`'den betikle | yok |
| 6.1 Uygulama ekran görüntüleri | uygulamadan ekran alıntısı | yok |
| (öneri) Örnek kare + iskelet | bir AUTSL karesine MediaPipe çizimi | yok |
