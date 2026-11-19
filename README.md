# Derin Ogrenme ile Gercek Zamanli Turk Isaret Dili Tanima Sistemi

Web kamerasina yapilan Turk Isaret Dili (TID) kelime isaretlerini gercek zamanli
taniyip yaziya ceviren sistem. Bilgisayar muhendisligi bitirme projesi.

## Yontem ozeti

1. **Nokta cikarma** — MediaPipe Holistic her video karesinden el, vucut ve yuz
   noktalarini cikarir; video yerine bu koordinat dizileri (.npy) saklanir.
2. **Normalizasyon** — koordinatlar vucut merkezine tasinir ve omuz genisligine
   bolunur, boylece kisinin kameraya uzakligi ve boyu sonucu etkilemez.
3. **Modelleme** — ayni veri uzerinde LSTM/GRU ve Transformer karsilastirilir.
4. **Degerlendirme** — kisi bagimsiz test setinde dogruluk, top-5 dogruluk ve
   karmasiklik matrisi.
5. **Gercek zamanli uygulama** — OpenCV ile kamera, kayan pencere, Streamlit arayuzu.

## Veri

AUTSL (ChaLearn surumu): 226 isaret, 43 kisi. Yalnizca RGB videolar kullanilir.
Bolunme kisi bagimsizdir: 31 egitim / 6 dogrulama / 6 test kisisi. Videolar ve
uretilen .npy dosyalari boyutlari nedeniyle depoya dahil edilmemistir.

## Kurulum

```
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Klasor yapisi

| Klasor | Icerik |
|---|---|
| `data/raw/{train,val,test}/` | AUTSL RGB videolari |
| `data/processed/{train,val,test}/` | MediaPipe nokta dizileri (.npy) |
| `data/labels/` | Etiket CSV dosyalari |
| `src/` | Python modulleri |
| `notebooks/` | Analiz ve deney defterleri |
| `models/` | Egitilmis model agirliklari |
| `app/` | Gercek zamanli uygulama |
| `reports/` | Grafikler ve rapor ciktilari |
