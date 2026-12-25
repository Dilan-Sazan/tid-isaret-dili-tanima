# Sunum metni (22 Aralık 2026, en fazla 10 dakika)

Konuşur gibi yazıldı. Ezberlemen gerekmiyor: her slaytın **kalın** cümlesi ana fikir, gerisini kendi cümlelerinle söyleyebilirsin.
Toplam ≈ 9 dakika + kısa demo. Köşeli parantezler sahne notu, okunmaz.

---

## 1 · Kapak (~20 sn)

Merhaba, ben Dilan Sazan. **Bitirme projem, web kamerasına yapılan Türk İşaret Dili kelimelerini gerçek zamanlı tanıyıp yazıya ve sese çeviren bir sistem.**
Önce problemi, sonra veriyi ve yöntemi, ardından sonuçları anlatacağım; en sonda da uygulamayı ve canlı kullanırken öğrendiklerimi göstereceğim.

## 2 · Problem (~45 sn)

Şöyle bir sahne düşünelim: işitme engelli bir hasta hastaneye geliyor. Derdini işaret diliyle anlatıyor ama karşısındaki görevli işaret dili bilmiyor, tercüman da yok. **Hasta işaretle anlatıyor, görevli anlamıyor.**
Benim amacım bu ikisinin arasına bir köprü koymak: hasta kameraya işareti yapıyor, sistem tanıyor, görevli ekranda okuyor ve sesli duyuyor.
Bunu yaparken kendime dört kısıt koydum. Ek cihaz yok, sadece web kamerası. GPU yok, sıradan bir laptop. Gerçek zamanlı çalışmalı. Ve en önemlisi: sistemi, **eğitimde hiç görmediği kişilerle** test ettim. Çünkü hastaneye gelen hasta da modelin daha önce gördüğü biri olmayacak.

## 3 · Veri (~50 sn)

Veri olarak AUTSL'yi kullandım. Türk İşaret Dili için hazırlanmış bir veri seti: 226 kelime, 43 kişi, yaklaşık 36 bin video.
Bu veri setinin güzel yanı kişilere göre bölünmüş olması: **31 kişiyle eğitiyorum, 6 kişiyle en iyi modeli seçiyorum, hiç görmediği 6 kişiyle de sınıyorum.** Bölümler arasında ortak kişi olmadığını ayrıca kontrol ettim.
Videoları doğrudan modele vermedim. MediaPipe adlı araçla her karedeki vücut, el ve dudak noktalarını çıkardım; sağdaki görselde gördüğünüz gibi. Böylece 13 GB'lık video 2,3 GB'lık sayıya indi. Model arka planı, kıyafeti, ışığı görmüyor; **sadece hareketi görüyor.** Laptopta hızlı çalışabilmesinin sebebi de bu.

## 4 · Yöntem (~50 sn)

Sistemin akışı şöyle. Kameradan gelen her karede MediaPipe 115 nokta veriyor.
Sonra bu noktaları **kişinin omuzlarına göre** düzenliyorum: omuzların ortası merkez, omuz genişliği ölçü birimi. Böylece kişi kameraya yakın da otursa uzak da dursa model aynı şeyi görüyor.
Bazen el bulunamıyor; modele bunu da "bu karede sol el yok" diye ayrıca söylüyorum. Videolar farklı uzunlukta olduğu için hepsini 64 kareye eşitliyorum. Model de en olası kelimeyi ve üç adayı veriyor.
Burada altını çizmek istediğim şey şu: **eğitimde ve canlı uygulamada aynı kod çalışıyor.** Aynı girdiyi iki yoldan geçirip farkın sıfır olduğunu test ettim. Bu ikisi farklı olsaydı program hata vermezdi, model sadece sessizce tanımamaya başlardı.

## 5 · Ölçümle verilen kararlar (~60 sn)

Projede en çok önem verdiğim şey şu oldu: **ayarları tahminle değil, ölçerek seçtim.** Üç örnek vereyim.
Birincisi, başta her işareti 48 kareye sıkıştırıyordum. Bütün videoların uzunluğunu ölçünce ortancanın 60 olduğunu ve videoların yüzde 81'ini sıkıştırdığımı gördüm; sıkıştırmak bilgi kaybettirir. 64'e çıkardım.
İkincisi, veri artırma. Planda büyütme ve kaydırma da vardı. Ölçtüm, etkileri neredeyse sıfır çıktı, çünkü omuza göre normalleştirme bunu zaten geri alıyor. İkisini çıkardım; aynalama, zaman bükme, döndürme, gürültü ve parça düşürme kaldı.
Üçüncüsü, öğrenme hızı. Transformer, LSTM'in kullandığı hızda eğitilince ıraksadı, yani hiç öğrenemedi. Ona kendi kararlı hızını verdim. Böyle yapmasaydım "Transformer kötü" sonucu modelden değil, yanlış ayardan gelirdi.

## 6 · Modeller (~45 sn)

Üç modeli karşılaştırdım: LSTM, GRU ve Transformer. LSTM ve GRU işareti kare kare, sırayla okuyor. Transformer ise 64 kareye birden bakıp hangi karenin hangisiyle ilgili olduğunu kendisi buluyor.
Karşılaştırmayı adil yapmak için **üçü de aynı iskeleti kullanıyor, sadece ortadaki gövde değişiyor.** Büyüklükleri de birbirine yakın. Transformer başta LSTM'in yarısı kadardı; kaybetseydi sebebin mimari mi yoksa küçüklük mü olduğunu bilemezdim, bu yüzden büyüttüm.
Sondaki dikkat katmanı da şunu yapıyor: işaretin başı ve sonu elin kalkıp inmesi, asıl anlamlı kısım ortada. Model hangi karelerin önemli olduğuna kendisi karar veriyor.

## 7 · Sonuçlar, 50 kelime (~45 sn)

Önce 50 kelimelik bir alt kümeyle denedim. Hiç görülmemiş 6 kişide **Transformer yüzde 92,16, LSTM yüzde 86** aldı; yani Transformer 6 puan önde. Rastgele tahminin yüzde 2 olduğunu düşünürsek bu çok yüksek.
Sağdaki eğrilerde Transformer'ın hem daha hızlı öğrendiği hem de daha yukarı çıktığı görülüyor.
Beklemediğim bir sonuç da oldu: **Transformer en hızlı model de çıktı.** Çünkü kareleri sırayla beklemiyor, hepsini aynı anda işliyor. Hem daha doğru hem daha hızlı olduğu için uygulamada onu kullandım.

## 8 · Sonuçlar, 226 kelime (~50 sn)

Sonra 226 kelimenin tamamına geçtim. Burada rastgele tahmin yüzde yarımın bile altında, yani çok daha zor bir problem.
**Transformer yüzde 91,39, LSTM yüzde 79,18 aldı. Fark 12 puan; 50 kelimede 6 puandı.** Yani kelime sayısı arttıkça Transformer'ın üstünlüğü büyüyor. Model ilk beş tahmininde doğru cevabı yüzde 98,7 oranında buluyor.
Hatalara da baktım. En çok karışan çiftler el hareketi birbirine benzeyen işaretler; örneğin "ağır" ile "hafif" anlam olarak zıt ama hareketleri neredeyse aynı. Yani model saçma hatalar yapmıyor, insanın da zorlanacağı yerlerde zorlanıyor.

## 9 · Uygulama (~40 sn + demo)

Bu modeli hastane senaryosu için bir uygulamaya çevirdim. 226 kelimeden hastanede işe yarayacak 42 kelimeyi seçtim: doktor, ilaç, yardım, tuvalet, evet, hayır gibi. Bu sette **testte yüzde 92,37** aldı.
Kullanımı çok basit: **elini kaldırıyorsun, işareti yapıyorsun, elini indiriyorsun; kelime ekrana yazılıyor ve cümleye ekleniyor.** İstenirse sesli okunuyor. GPU olmadan, laptopta saniyede 15–20 kare işliyor.
Şimdi kısaca göstereyim.
[Demo / video: "hasta", "yardım", "evet". Demo sırasında konuşma: "Elimi kaldırdım, kayıt başladı… işareti yapıyorum… indirdim, kelime geldi. Altta en olası üç aday da görünüyor."]

## 10 · Canlı kullanımdan öğrenilenler (~60 sn)

Burası bence projenin en öğretici kısmı. **Testte yüzde 92 alan model, canlı kamerada yeni bir kullanıcıyla daha kötüydü.** Nedenini tahmin etmek yerine ölçtüm ve dört şey buldum.
Bir: kadraj. Kullanıcı laptopa çok yakın oturunca sol eli görüntüden çıkıyordu; karelerin sadece yüzde 16'sında bulunuyordu. Geri çekilince yüzde 85–100'e çıktı. Uygulamaya "geri çekil" uyarısı ekledim.
İki: boştaki el. Tek elle yapılan "ben" işaretinde diğer el görünmeyince model "kötü" diyordu, çünkü eğitim videolarında boştaki el hep görünüyor. El görününce 6'da 6 doğru.
Üç: bazı işaretleri kullanıcı ters elle yaptı. Artık her işareti hem normal hem aynalı tahmin edip ortalamasını alıyorum.
Dört: başta sürekli son iki saniyeye bakıyordum ve işaretin yarısını yakalıyordum. Artık el kalkınca kaydı başlatıp inince bitiriyorum.
**Bu sorunların hiçbiri test setinde görünmüyordu;** ancak gerçekten kullanınca ortaya çıktı.

## 11 · Kısıtlar ve gelecek (~35 sn)

Sistemin eksiklerini de açıkça söylemek istiyorum. Sistem tek tek kelime tanıyor, gerçek cümle tanımıyor. Hastane için önemli bir eksik var: veri setinde "ağrı" ve "baş, karın" gibi vücut kısımları yok; bunun için yeni veri toplamak gerekiyor. Eğitimde sadece 31 kişi var ve kayıtlar benzer ortamlarda çekilmiş.
Sıradaki en umut verici adım **kişiye uyarlama:** kullanıcı her kelimeyi 5–10 kez yapıyor, model kısa bir eğitimle ona alışıyor.

## 12 · Özet (~25 sn)

Özetlersem: **sıradan bir laptop ve web kamerasıyla, hiç görülmemiş kişilerde, 42 kelimelik hastane setinde yüzde 92 doğruluk** elde ettim. 226 kelimenin tamamında Transformer yüzde 91 aldı ve adil koşullarda LSTM'den 12 puan daha iyi çıktı. Canlı kullanımdaki düşüşü de ölçerek açıkladım ve çözdüm.
Dinlediğiniz için teşekkür ederim, sorularınızı alabilirim.
