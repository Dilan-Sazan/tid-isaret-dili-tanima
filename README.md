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

:: 4. Egit (hastane iletisim seti, 42 kelime; CPU'da ~80 dk)
.venv\Scripts\python src\egit.py --model transformer --sinif-listesi hastane --artirma --yigin 64
::    ilk 50 kelime / 226 kelimenin tamami (GPU onerilir: notebooks\colab_egitim.ipynb)
.venv\Scripts\python src\egit.py --model transformer --sinif-sayisi 50 --artirma

:: 5. Degerlendir (kisi bagimsiz test seti)
.venv\Scripts\python src\degerlendir.py --model models\transformer_42sinif_hastane_en_iyi.pt --bolum test

:: 6. Uygulama (Streamlit arayuzu, http://localhost:8501) - ya da uygulama_baslat.bat
.venv\Scripts\python -m streamlit run app\streamlit_uygulama.py --server.address localhost
::    ayni tanima, OpenCV penceresinde (gelistirme / teshis icin)
.venv\Scripts\python app\gercek_zamanli.py --model models\transformer_42sinif_hastane_en_iyi.pt

:: 7. Canli yolu etiketli test videolariyla olc (kamera gerekmez)
.venv\Scripts\python app\gercek_zamanli.py --model models\transformer_42sinif_hastane_en_iyi.pt --video-testi 100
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

## Sonuçlar

Bütün sonuçlar **kişi bağımsız**: test setindeki 6 kişi eğitimde hiç yok
(eğitim 31, doğrulama 6, test 6 farklı kişi; çakışma defterde ayrıca
sınanıyor). Ayrıntılı tablolar `reports/*_test_*` dosyalarında: sınıf bazında
F1, kişi bazında doğruluk, en çok karışan çiftler, karmaşıklık matrisi.

### Model karşılaştırması

| Model | Kelime | Doğrulama | **Test** | Test ilk-5 | Makro F1 |
|---|---|---|---|---|---|
| **Transformer** | 50 | %94,97 | **%92,16** | %99,28 | 0,920 |
| GRU | 50 | %89,13 | – | – | – |
| LSTM | 50 | %88,62 | %86,01 | %99,03 | 0,861 |
| LSTM, artırmasız | 50 | %87,90 | – | – | – |
| **Transformer** | 226 | %91,44 | **%91,39** | %98,66 | 0,912 |
| LSTM | 226 | %79,54 | %79,18 | %96,39 | 0,790 |
| **Transformer, hastane seti** | 42 | %92,98 | **%92,37** | %98,85 | 0,923 |

Rastgele tahmin: 50 kelimede %2,0, 226 kelimede %0,44, 42 kelimede %2,38.

- **Transformer, LSTM'den 6 puan iyi** (50 kelime, test). Aynı zamanda en hızlı
  model (zaman ekseninde paralel).
- **Veri artırmanın katkısı +0,7 puan** (LSTM, 50 kelime, doğrulama).
- **226 kelimede fark büyüyor: Transformer %91,39, LSTM %79,18 (+12,2 puan;
  50 kelimede +6,2).** Transformer LSTM'in test hatalarının %59'unu gideriyor.
  En çok karışanlar biçimce yakın işaretler: Transformer'da ağır→hafif (%47),
  okul→çorba, oruç→okul, ocak→terazi; LSTM'de çekiç→acele, görmek→bakmak,
  ağır→hafif, dakika→doktor. Transformer'da en zayıflar dakika ve ağır
  (F1 0,55), doktor ve okul (0,62).
- **Hatanın kaynağı nokta çıkarma değil.** Doğruluk ile kişinin el tespit
  oranı arasındaki ilişki modellerin hiçbirinde anlamlı değil (r = 0,37 / 0,48 /
  −0,06; Transformer 226'da −0,25; yalnız 6 kişi olduğu için zayıf kanıt). Hatalar benzer işaretlerden
  geliyor.
- **Kişiye göre fark var:** 50 kelime Transformer'da kişi doğruluğu
  %87,8–96,5; signer14 bütün modellerde en zayıflardan.
- Transformer 226'da kişi doğruluğu %89,1–93,5 (en düşük signer30).

### Hastane iletişim seti (uygulamanın odağı)

Uygulama, işitme engelli bir hastanın hastanede temel ihtiyacını anlatmasına
odaklanıyor. AUTSL'nin 226 kelimesinden bu bağlama uyan 42 kelime seçildi
(`data/labels/hastane_seti.csv`):

| Kategori | Kelimeler |
|---|---|
| Sağlık (11) | doktor, hastane, hasta, ilaç, iğne, eczane, yara bandı, geçmiş olsun, kaza, tehlike, psikoloji |
| Durum (7) | yorgun, üzgün, ağlamak, kötü, iyi, acıkmak, zor |
| İhtiyaç (9) | yardım, tuvalet, içmek, yemek, yatak, yastık, telefon, beklemek, rica etmek |
| Soru / cevap (9) | evet, hayır, tamam, olmaz, nerede, nasıl, neden, kim, yarın |
| Kişi (4) | ben, sen, anne, baba |
| Nezaket (2) | teşekkür, özür dilemek |

"saat" bilinçli olarak dışarıda: 226 kelimede %29 oranında "doktor" sanılıyor.
**Kısıt:** AUTSL'de "ağrı" ve vücut kısımları (baş, karın, diş...) **yok**; bu
işaretler için yeni veri toplanması gerekir.

Sonuç: test %92,37, ilk-5 %98,85. Yorgun, yatak, yastık, tuvalet, kaza
F1 1,00; en zayıflar ben (0,71) ve ilaç (0,72). Eğitim CPU'da ~80 dakika.

### Gerçek zamanlı uygulama

İki arayüz, **tek tanıma çekirdeği**:

- `app/streamlit_uygulama.py` — kullanıcı arayüzü (`uygulama_baslat.bat`).
  Üç sekme: **Canlı tanıma** (kamera, tanınan kelime, ilk 3 aday, oluşan cümle,
  tarayıcının Türkçe sesiyle **sesli okuma**), **Kelimeler** (42 kelime
  kategorileriyle; seçilen kelimenin AUTSL'den iki kişiyle örnek videosu),
  **Sonuçlar** (test tabloları, kişi bazında doğruluk, karmaşıklık matrisi).
- `app/gercek_zamanli.py` — OpenCV penceresi; geliştirme, ölçüm ve teşhis
  araçları (`--video-testi`, `--kesit-kaydet`, `--tutarlilik-testi`).

İkisi de aynı `KesitTanici` sınıfını ve eğitimle **aynı ön işleme
fonksiyonlarını** kullanıyor (`--tutarlilik-testi` farkı 0 olarak doğruluyor).

**Canlı yol, etiketli videolarla ölçüldü** (`--video-testi`): test videoları
uygulamanın kendi koduyla baştan işlendi.

| Model | Canlı yol (100 test videosu) | Resmî test |
|---|---|---|
| Transformer 50 | %90,0 | %92,16 |
| Transformer hastane 42 | %92,0 | %92,37 |

**Canlı kamera denemesinden öğrenilenler** (26 Kasım 2026, yeni bir
kullanıcı, kesit kayıtları `--kesit-kaydet` ile ölçüldü):

1. **Görüntü MediaPipe'a aynalanmadan verilmeli.** İlk sürüm kareyi
   aynalıyordu; test videolarında %86 → düzeltince %90.
2. **Kayan pencere değil, işaret kesiti.** Sürekli "son 2 saniye"
   sınıflandırmak işaretin yarısını ya da el kaldırma geçişini
   sınıflandırıyordu (hiç yapılmayan kelimeler çıktı). Uygulama artık el
   kalkınca kaydı başlatıyor, el inince ya da eller 0,7 sn durunca kesitin
   tamamını tek seferde sınıflandırıyor; eğitimdeki durumla aynı.
3. **Kadraj en büyük etken.** Laptopa yakın oturan kullanıcıda kalça kadraj
   dışındaydı; sol el karelerin %16'sında, sağ el %52'sinde bulundu
   (AUTSL'de %85–95). Kullanıcı ~1,5 m geri çekilince eller %85–100 bulundu
   ve tanıma belirgin düzeldi. Uygulama artık "GERİ ÇEKİL" uyarısı, el çizgisi
   ve sol/sağ el göstergesi veriyor.
4. **Ters el.** Kullanıcı bir işareti AUTSL'dekilerin tersi elle yaptı
   (videodaki kişiyi ayna gibi taklit ederek). Kesit artık hem olduğu gibi hem
   aynalanmış sınıflandırılıp ortalama alınıyor: test %92,37 → %92,66,
   kullanıcının "tuvalet" kesitlerinde doğru oranı 2/6 → 4/6.
5. **Sonuç:** hasta %96, hayır %96, evet %79, ben %75, yardım %67 ile
   güvenilir tanındı; **tuvalet ve doktor bu kullanıcıda güvenilir değil**
   (rica etmek, yatak, hastane ile karışıyor). Test setindeki %92 ile canlı
   arasındaki fark kullanıcının işareti AUTSL'deki 31 kişiden farklı
   yapmasından ve kamera koşullarından geliyor. Olası iyileştirme: kullanıcının
   her kelimeyi 5–10 kez yaptığı örneklerle kısa ince ayar (kişiye uyarlama).

6. **Boştaki el de görünmeli.** Tek elle yapılan "ben" Streamlit'te çoğunlukla
   "kötü" çıktı. Ölçüm: kalça görüntünün %93'ünde (alt kenarda) iken işaret
   yapmayan el **hiçbir karede** bulunamadı (%0); AUTSL'de bu el kalça yanında
   duruyor ve %92–100 karede bulunuyor. Kullanıcı kalça %83'e gelecek kadar
   geri çekilince boştaki el %100 bulundu ve "ben" 6 denemenin **6'sında**
   birinci tahmin oldu (4'ü güven eşiğinin üstünde). "Geri çekil" uyarısının
   sınırı bu ölçüme göre %95'ten %85'e indirildi.

Hız (laptop CPU): 15–20 kare/sn. Darboğaz MediaPipe (40–55 ms/kare); model
6–7 ms, ön işleme 1,6 ms. Aynı model 226 kelimede de 15 ms altında.

**Önerilen kurulum:** kameradan ~2 m, kalça ve dinlenen eller görüntüde,
ışık önden, laptop şarjda. Laptopu biraz yükseltmek (kamera aşağı baksın)
kalçayı kadrajda tutarken yaklaşmayı sağlar; çok uzakta (omuz genişliği
görüntünün %8'i, AUTSL'de %21) eller küçülüp yer yer kayboluyor.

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

**Streamlit 1.60'ta medya uç noktası hatalı.** `st.image`/`st.video` dosyaları
bir HTTP uç noktasından sunuyor ve bu uç nokta gzip katmanıyla çakışıyor
(`Expected ASGI message 'http.response.start', but got 'http.response.body'`,
ilk denemede 1.662 kez). Sonuç: kamera görüntüsü titriyor, videolar açılmıyor.
Görüntüler bu yüzden HTML'e **base64 gömülü** gönderiliyor (WebSocket üzerinden).
AUTSL videoları MPEG-4 Part 2 (FMP4) kodlu ve tarayıcılar oynatamıyor; örnek
videolar **GIF'e** çevriliyor.

**Pilde Windows arka plan sürecini kısıyor.** Streamlit'te tanıma penceresiz
bir süreçte, önde tarayıcı var; Windows 11 "verimlilik modu" (EcoQoS) bu
süreci kıstı: MediaPipe 40 → 950 ms/kare, FPS 18 → 1–3, bir işaretten 5–15 kare
kaldı. Uygulama açılışta `SetProcessInformation(ProcessPowerThrottling)` ile
bunu kapatıyor (yönetici izni gerekmez; ctypes'ta argüman türleri açıkça
verilmeli, yoksa 64 bitte süreç tanıtıcısı bozuluyor).

**Bellek, işçi sayısını sınırlar.** 15,4 GB RAM'de 6 işçi uygun. 8 ve 12 işçi
denendi: sistem takasa düşüyor ve hız 0,7'den 0,1 video/sn'ye **çöküyor**.
Daha fazla işçi daha hızlı değil, daha yavaş. Eğitimde de aynı ders:
`--paket --isci 2` ~7,5 GB RAM tuttu (her işçi paketi ayrıca açıyor); yerel
eğitimde `--isci 0` ve tek tek `.npy` okuma ~0,5 GB ile aynı hızda.

---

## Klasör yapısı

| Klasör | İçerik |
|---|---|
| `data/raw/{train,val,test}/` | AUTSL RGB videoları (depoya girmez) |
| `data/processed/{train,val,test}/` | Nokta dizileri `.npy` (depoya girmez) |
| `data/labels/` | Etiket CSV'leri ve 226 işaretin TR/EN listesi |
| `src/` | Python modülleri |
| `app/` | `streamlit_uygulama.py` (arayüz), `gercek_zamanli.py` (tanıma çekirdeği, OpenCV penceresi, ölçüm araçları) |
| `models/` | Eğitilmiş model ağırlıkları |
| `reports/` | Grafikler, karmaşıklık matrisleri, ölçüm raporları |
| `notebooks/` | Analiz defterleri |

---

## Durum

Planın yedi adımı tamam: nokta çıkarma (36.302 video), normalizasyon, 50 ve
226 kelime, LSTM/GRU/Transformer karşılaştırması, veri artırma (etkisi
ölçüldü), kişi bağımsız test, gerçek zamanlı kamera uygulaması.

Uygulama: Streamlit arayüzü (canlı tanıma, kelime örnekleri, sonuçlar,
sesli okuma) ve 42 kelimelik hastane iletişim seti.

Açık kalanlar: kişiye uyarlama (isteğe bağlı), tez metni.
