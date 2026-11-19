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
