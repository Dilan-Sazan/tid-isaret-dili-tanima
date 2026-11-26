"""
Gerçek zamanlı Türk İşaret Dili tanıma
======================================

Kullanım
--------
  # Kamerayla canlı tanıma
  .venv\\Scripts\\python app\\gercek_zamanli.py --model models\\lstm_20sinif_kisiayir_en_iyi.pt

  # Pencere açmadan hız ölçümü (15 saniye)
  .venv\\Scripts\\python app\\gercek_zamanli.py --model ... --penceresiz --sure 15

  # Eğitimdeki ön işlemeyle BİREBİR aynı mı? (model gerekmez)
  .venv\\Scripts\\python app\\gercek_zamanli.py --tutarlilik-testi

  # Kamera yerine video dosyası (aynı canlı yol, sadece kaynak farklı)
  .venv\\Scripts\\python app\\gercek_zamanli.py --model ... --video yol.mp4

  # Uçtan uca sınama: etiketi bilinen AUTSL test videolarını canlı yoldan
  # geçirip doğru tanınıyor mu bak (kamera gerekmez)
  .venv\\Scripts\\python app\\gercek_zamanli.py --model ... --video-testi 100

Üç tasarım kararı ve gerekçeleri
--------------------------------

1. PENCERE SANİYEYLE TANIMLI, KARE SAYISIYLA DEĞİL.
   Ölçtük: bu makinede kamera çizimle ~15, çizimsiz ~25 kare/saniye veriyor;
   AUTSL videoları ise 30 FPS. Pencereyi "son 48 kare" diye tanımlasaydık, 15
   FPS'te 3,2 saniyelik, 30 FPS'te 1,6 saniyelik bir aralığa bakardık - yani
   aynı işaret farklı hızda görünürdü ve model şaşırırdı.
   Pencere "son 2 saniye" diye tanımlanıp sabit 48 kareye yeniden örnekleniyor.
   Kamera kaç FPS verirse versin modele giden dizi aynı: eğitimdekiyle aynı.

2. ÖN İŞLEME EĞİTİMLE AYNI FONKSİYONLARI KULLANIYOR.
   Normalizasyon, NaN doldurma, varlık bayrakları ve yeniden örnekleme
   `src/` içindeki aynı fonksiyonlardan geliyor; burada kopyalanmış bir ikinci
   uygulama YOK. Sebebi: eğitim ve çıkarım ön işlemesi arasındaki en küçük
   fark sessizce doğruluğu yok eder, hata mesajı vermez. `--tutarlilik-testi`
   bunu ayrıca kanıtlıyor.

3. HAREKET EŞİĞİ: kişi hareketsizken tahmin yapılmıyor.
   Kayan pencere her an bir sınıf üretir; kişi elini indirip beklediğinde de
   üretir ve ekranda rastgele kelimeler akar. Elin hareket enerjisi eşiğin
   altındaysa "bekleniyor" yazılıyor.
   Not: bu gerçek bir işaret sınırı belirleme (segmentasyon) çözümü DEĞİL,
   pratik bir kapı. Sürekli işaret dilinde işaretin nerede başlayıp bittiğini
   bulmak başlı başına bir problem ve bu projenin kapsamı dışında (izole
   kelime tanıma yapıyoruz).

4. MEDIAPIPE'A AYNALANMAMIŞ GÖRÜNTÜ GİDİYOR, AYNA SADECE EKRANDA.
   AUTSL videolarında kamera kişinin karşısında ve görüntü çevrilmemiş;
   web kamerası da aynı açıyı verir. İlk sürüm kareyi MediaPipe'tan ÖNCE
   aynalıyordu: bu, sağ elini kullanan kullanıcıyı modele solak gibi
   gösterir. Model eğitimde örneklerin yarısını aynalanmış gördüğü için
   bunu tamamen kaçırmazdı, ama asıl dağılım aynalanmamış olan.
   Kullanıcı kendini aynadaki gibi görmeye alışık, o yüzden görüntü sadece
   ekrana çizilirken çevriliyor. `--ayna-girdi` eski davranışı
   karşılaştırma için geri getirir.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections import deque
from pathlib import Path

import numpy as np

PROJE_KOK = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJE_KOK / "src"))

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2                                                      # noqa: E402
import torch                                                    # noqa: E402

from nokta_cikar import normalize_et                             # noqa: E402
from veri_kumesi import (BACAK, nan_doldur, sinif_adlari,        # noqa: E402
                         varlik_bayraklari, zaman_ekseninde_ornekle)
from modeller import model_olustur                               # noqa: E402
from artirma import aynala                                       # noqa: E402

getattr(sys.stdout, "reconfigure", lambda **_: None)(encoding="utf-8")

import mediapipe as mp                                           # noqa: E402

mp_holistic = mp.solutions.holistic
mp_cizim = mp.solutions.drawing_utils
mp_stil = mp.solutions.drawing_styles

VUCUT_SAYISI, EL_SAYISI, YUZ_SAYISI = 33, 21, 468


# --------------------------------------------------------------- Windows hız kısıtlaması

def arka_plan_kisitlamasini_kapat() -> bool:
    """Windows'un bu süreci "verimlilik modu"na (EcoQoS) almasını engeller.

    Neden: Streamlit arayüzünde tanıma, penceresi olmayan bir Python
    sürecinde çalışıyor; önde tarayıcı var. Pilde ve "Dengeli" güç planında
    Windows 11 bu süreci arka plan işi sayıp kıstı: ölçülen MediaPipe süresi
    40-50 ms/kare'den 250-950 ms/kare'ye çıktı, FPS 18-22'den 1-3'e düştü ve
    bir işaretten 5-15 kare kaldı. OpenCV penceresi önde olduğu için bu
    sorun orada görülmedi. SetProcessInformation(ProcessPowerThrottling)
    yönetici izni gerektirmiyor. Windows dışında hiçbir şey yapmaz.
    """
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    class _GucDurumu(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG),
                    ("StateMask", wintypes.ULONG)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    # Türler açıkça verilmeli: 64 bitte süreç tanıtıcısı (-1) int'e sığmıyor
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int,
                                          ctypes.c_void_p, wintypes.DWORD]
    k32.SetProcessInformation.restype = wintypes.BOOL
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    surec = k32.GetCurrentProcess()
    # ControlMask=EXECUTION_SPEED(1), StateMask=0 -> kısıtlama KAPALI
    durum = _GucDurumu(1, 0x1, 0x0)
    ok = bool(k32.SetProcessInformation(surec, 4,      # 4 = ProcessPowerThrottling
                                        ctypes.byref(durum), ctypes.sizeof(durum)))
    k32.SetPriorityClass(surec, 0x8000)                # ABOVE_NORMAL_PRIORITY_CLASS
    return ok


# --------------------------------------------------------------- ön işleme

def dudak_indeksleri() -> list[int]:
    return sorted({i for b in mp.solutions.face_mesh_connections.FACEMESH_LIPS
                   for i in b})


def kareyi_cevir(sonuc, yuz_ind: list[int]) -> np.ndarray:
    """MediaPipe sonucunu (115, 3) diziye çevirir; eksikler NaN.

    nokta_cikar.py'deki `_kareyi_cevir` ile AYNI sırayı üretmek zorunda:
    vücut (33), sol el (21), sağ el (21), dudak (40).
    """
    def al(liste, beklenen, indeksler=None):
        if liste is None:
            adet = len(indeksler) if indeksler is not None else beklenen
            return np.full((adet, 3), np.nan, dtype=np.float32)
        ham = np.array([[n.x, n.y, n.z] for n in liste.landmark], dtype=np.float32)
        return ham[indeksler] if indeksler is not None else ham

    return np.concatenate([
        al(sonuc.pose_landmarks, VUCUT_SAYISI),
        al(sonuc.left_hand_landmarks, EL_SAYISI),
        al(sonuc.right_hand_landmarks, EL_SAYISI),
        al(sonuc.face_landmarks, YUZ_SAYISI, yuz_ind),
    ], axis=0)


def pencereyi_hazirla(kareler: list[np.ndarray], uzunluk: int,
                      bacaklari_at: bool = True,
                      varlik_ekle: bool = True) -> np.ndarray:
    """Ham kare listesini model girdisine çevirir.

    Eğitimdeki `AutslVeriKumesi.__getitem__` ile AYNI sırayı izliyor:
    varlık bayrakları -> normalizasyon -> NaN doldurma -> bacakları at ->
    yassılaştır + bayrak ekle -> yeniden örnekle.
    """
    dizi = np.stack(kareler).astype(np.float32)          # (T, 115, 3)

    bayrak = varlik_bayraklari(dizi) if varlik_ekle else None
    dizi, _ = normalize_et(dizi)
    dizi = nan_doldur(dizi)

    if bacaklari_at:
        tut = [j for j in range(dizi.shape[1]) if j not in BACAK]
        dizi = dizi[:, tut, :]

    T = dizi.shape[0]
    oznitelik = dizi.reshape(T, -1)
    if bayrak is not None:
        oznitelik = np.concatenate([oznitelik, bayrak], axis=1)
    return zaman_ekseninde_ornekle(oznitelik, uzunluk).astype(np.float32)


def el_hareketi(kareler: list[np.ndarray]) -> float:
    """El noktalarının pencere içindeki ortalama oynaması.

    Kişi hareketsizken tahmin yapmamak için kapı olarak kullanılıyor.
    """
    if len(kareler) < 3:
        return 0.0
    d = np.stack(kareler)[:, 33:75, :2]                  # sadece eller
    # Bir sutunun TUM kareleri NaN ise (el hic bulunamadiysa) nanstd
    # "Degrees of freedom <= 0" uyarisi basar. Sonuc dogru (o sutun NaN kalir
    # ve asagida suzuluyor), uyari her karede tekrarlamasin diye susturuluyor.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        s = np.nanstd(d.reshape(d.shape[0], -1), axis=0)
    s = s[np.isfinite(s)]
    return float(s.mean()) if s.size else 0.0


# --------------------------------------------------------------- model

@torch.no_grad()
def olasilik_hesapla(model, kareler, uzunluk: int, cihaz,
                     ayna_ortalama: bool = True) -> np.ndarray:
    """Kesitin sınıf olasılıkları. ayna_ortalama=True: kesit hem olduğu gibi
    hem aynalanmış hâliyle sınıflandırılıp ortalama alınır.

    Neden: canlı denemede kullanıcı "tuvalet"i AUTSL'deki kişilerin tersi
    olan eliyle yaptı (videodaki kişiyi ayna gibi taklit etti) ve model
    "rica etmek" dedi; aynı kesitler aynalanınca "tuvalet" %75-80 çıktı.
    Solak kullanıcılarda da aynı durum olur. Model eğitimde örneklerin
    yarısını aynalanmış gördüğü için iki hâl de geçerli girdi. Test setinde
    ölçüldü: tek yön %92,37, ayna ortalamalı %92,66 (zararı yok).
    """
    dizi = np.stack(kareler).astype(np.float32)
    girdiler = [dizi, aynala(dizi)] if ayna_ortalama else [dizi]
    x = np.stack([pencereyi_hazirla(list(d), uzunluk) for d in girdiler])
    cikti = model(torch.from_numpy(x).to(cihaz))
    return torch.softmax(cikti, dim=1).mean(0).cpu().numpy()


def modeli_yukle(yol: Path, cihaz) -> tuple[torch.nn.Module, dict]:
    kayit = torch.load(yol, map_location=cihaz, weights_only=False)
    model = model_olustur(kayit["model_adi"],
                          oznitelik=kayit["oznitelik"],
                          sinif=kayit["sinif_adedi"],
                          dropout=kayit.get("dropout", 0.3))
    model.load_state_dict(kayit["durum"])
    model.to(cihaz).eval()
    return model, kayit


def etiket_adlari(kayit: dict) -> dict[int, str]:
    """Model çıkışındaki indeksi Türkçe kelimeye çevirir."""
    adlar = sinif_adlari()
    eslem = {}
    for cikis_ind, gercek in kayit["sinif_eslem"].items():
        tr, _ = adlar.get(int(gercek), (f"sinif_{gercek}", ""))
        eslem[int(cikis_ind)] = tr
    return eslem


# --------------------------------------------------------------- ana döngü

def calistir(arg) -> dict:
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kayit = modeli_yukle(Path(arg.model), cihaz)
    adlar = etiket_adlani = etiket_adlari(kayit)
    uzunluk = kayit.get("uzunluk", 48)
    yuz_ind = dudak_indeksleri()

    print(f"[model] {kayit['model_adi']}, {kayit['sinif_adedi']} sınıf, "
          f"dizi uzunluğu {uzunluk}, cihaz {cihaz}")
    print(f"[model] eğitimdeki doğrulama doğruluğu: "
          f"%{kayit.get('dogrulama_dogrulugu', 0)*100:.1f}")
    print(f"[pencere] {arg.pencere_saniye} saniye -> {uzunluk} kareye örneklenir "
          f"(kamera FPS'inden bağımsız)")

    kaynak = arg.video if arg.video else arg.kamera
    yakala = cv2.VideoCapture(kaynak)
    if not yakala.isOpened():
        sys.exit(f"[hata] Kaynak açılamadı: {kaynak}")
    # Video dosyasında zaman damgası VİDEONUN zamanı (kare no / FPS) olmalı,
    # duvar saati değil: dosya, işlenme hızından bağımsız olarak 30 FPS'tir.
    video_fps = (yakala.get(cv2.CAP_PROP_FPS) or 30.0) if arg.video else None

    tampon: deque = deque()          # (zaman, nokta dizisi)
    tahmin_gecmisi: deque = deque(maxlen=arg.yumusatma)
    sayac = {"kare": 0, "tahmin": 0}
    sure = {"kamera": 0.0, "mediapipe": 0.0, "onisleme": 0.0, "model": 0.0}
    t_baslangic = time.perf_counter()
    son_tahmin = ("bekleniyor", 0.0, [])

    with mp_holistic.Holistic(static_image_mode=False,
                              model_complexity=arg.karmasiklik,
                              smooth_landmarks=True,
                              refine_face_landmarks=False,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            if arg.sure and time.perf_counter() - t_baslangic > arg.sure:
                break

            t0 = time.perf_counter()
            okundu, kare = yakala.read()
            t1 = time.perf_counter()
            if not okundu:
                break
            if arg.ayna_girdi:
                kare = cv2.flip(kare, 1)      # eski davranış (karşılaştırma için)

            rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            sonuc = holistic.process(rgb)
            t2 = time.perf_counter()

            simdi = (sayac["kare"] / video_fps if video_fps
                     else time.perf_counter())
            tampon.append((simdi, kareyi_cevir(sonuc, yuz_ind)))
            # Pencereyi SANİYEYE göre kırp (kare sayısına göre değil)
            while tampon and simdi - tampon[0][0] > arg.pencere_saniye:
                tampon.popleft()

            sayac["kare"] += 1
            sure["kamera"] += t1 - t0
            sure["mediapipe"] += t2 - t1

            # Tahmin her karede değil, belirli aralıklarla (hesabı boşa harcamamak için)
            if (sayac["kare"] % arg.tahmin_araligi == 0
                    and len(tampon) >= arg.en_az_kare):
                kareler = [k for _, k in tampon]
                hareket = el_hareketi(kareler)

                if hareket < arg.hareket_esigi:
                    tahmin_gecmisi.clear()
                    son_tahmin = ("bekleniyor", 0.0, [])
                else:
                    t3 = time.perf_counter()
                    x = pencereyi_hazirla(kareler, uzunluk)
                    t4 = time.perf_counter()
                    with torch.no_grad():
                        cikti = model(torch.from_numpy(x).unsqueeze(0).to(cihaz))
                        olasilik = torch.softmax(cikti, dim=1)[0].cpu().numpy()
                    t5 = time.perf_counter()

                    sure["onisleme"] += t4 - t3
                    sure["model"] += t5 - t4
                    sayac["tahmin"] += 1

                    # Yumuşatma: son birkaç tahminin ortalaması. Tek pencereye
                    # bakmak ekranda titreme yaratıyor; ortalama kararlılaştırıyor.
                    tahmin_gecmisi.append(olasilik)
                    ort = np.mean(tahmin_gecmisi, axis=0)
                    sira = ort.argsort()[::-1][:3]
                    ilk3 = [(adlar.get(int(i), str(i)), float(ort[i])) for i in sira]
                    if ort[sira[0]] >= arg.guven_esigi:
                        if son_tahmin[0] != ilk3[0][0]:
                            # Kayit: canli denemede ne tanindi (sonradan inceleme icin)
                            print(f"[{time.perf_counter()-t_baslangic:6.1f} sn] "
                                  + "  ".join(f"{a} %{p*100:.0f}" for a, p in ilk3),
                                  flush=True)
                        son_tahmin = (ilk3[0][0], ilk3[0][1], ilk3)
                    else:
                        # Esik altinda da en guclu adayi goster (turuncu, "?"):
                        # kullanici modelin ne dusundugunu gorebilsin.
                        son_tahmin = (f"{ilk3[0][0]} ?", float(ort[sira[0]]), ilk3)

            if not arg.penceresiz:
                ekrani_ciz(kare, sonuc, son_tahmin, sayac, t_baslangic,
                           len(tampon), arg)
                cv2.imshow("TID gercek zamanli tanima", kare)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    yakala.release()
    cv2.destroyAllWindows()

    gecen = time.perf_counter() - t_baslangic
    return {"kare": sayac["kare"], "tahmin": sayac["tahmin"],
            "sure": gecen, "asama": sure}


def ekrani_ciz(kare, sonuc, tahmin, sayac, t0, tampon_boyu, arg) -> None:
    """Kareyi YERİNDE değiştirir: iskelet -> ayna -> yazılar."""
    if arg.iskelet_ciz:
        if sonuc.pose_landmarks:
            mp_cizim.draw_landmarks(
                kare, sonuc.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_stil.get_default_pose_landmarks_style())
        for el in (sonuc.left_hand_landmarks, sonuc.right_hand_landmarks):
            if el:
                mp_cizim.draw_landmarks(
                    kare, el, mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_stil.get_default_hand_landmarks_style(),
                    connection_drawing_spec=mp_stil.get_default_hand_connections_style())

    # İskelet MediaPipe'ın gördüğü (çevrilmemiş) kareye çizildi; şimdi
    # kullanıcı kendini aynadaki gibi görsün diye çeviriyoruz. Yazılar
    # çevirmeden SONRA yazılıyor ki ters okunmasın.
    if not arg.ayna_girdi and not arg.video:
        kare[:] = cv2.flip(kare, 1)

    h, w = kare.shape[:2]
    kelime, guven, ilk3 = tahmin

    # Üstte büyük tahmin kutusu
    cv2.rectangle(kare, (0, 0), (w, 70), (0, 0, 0), -1)
    renk = (0, 255, 0) if guven >= arg.guven_esigi else (0, 200, 255)
    cv2.putText(kare, kelime.upper(), (14, 48), cv2.FONT_HERSHEY_SIMPLEX,
                1.3, renk, 3, cv2.LINE_AA)
    if guven > 0:
        cv2.putText(kare, f"{guven*100:.0f}%", (w - 120, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, renk, 2, cv2.LINE_AA)

    # Altta ilk 3 aday ve ölçümler
    fps = sayac["kare"] / max(time.perf_counter() - t0, 1e-6)
    satirlar = [f"FPS {fps:.1f}   pencere {tampon_boyu} kare   "
                f"tahmin {sayac['tahmin']}"]
    for ad, p in ilk3[:3]:
        satirlar.append(f"  {ad:<18s} {p*100:4.0f}%")
    satirlar.append("cikis: q")
    for i, s in enumerate(satirlar):
        y = h - 18 * (len(satirlar) - i)
        cv2.putText(kare, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kare, s, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)


# --------------------------------------------------------------- işaret kesiti modu

def el_aktif(nokta: np.ndarray, alt_sinir: float) -> bool:
    """Bu karede en az bir el "işaret yapma" konumunda mı?

    El bulunamadıysa (kadraj dışında, kucakta) aktif değil. El bulunduysa
    bileği omuz hizasının çok altında olmamalı: masaya ya da dizlere
    bırakılmış el dinlenme konumudur. Sınır omuz genişliği cinsinden
    (`alt_sinir` x omuz genişliği), böylece kameraya uzaklıktan bağımsız.
    "ben" gibi göğse dokunan işaretler omuzun ~0,5 omuz genişliği altında
    kalıyor. Varsayılan 1,0: ilk denemede 1,3 masada oturan kullanıcının
    dinlenen ellerini "aktif" saydı ve kayıt 4 sn sınırına kadar sürdü.
    """
    bilekler = [nokta[33 + 0], nokta[54 + 0]]        # sol / sağ el bileği
    bilekler = [b for b in bilekler if not np.isnan(b[0])]
    if not bilekler:
        return False
    sol, sag = nokta[11, :2], nokta[12, :2]
    if np.isnan(sol).any() or np.isnan(sag).any():
        return True                                   # omuz yoksa el varlığı yeter
    omuz_y = (sol[1] + sag[1]) / 2.0
    genislik = float(np.linalg.norm(sol - sag)) or 1e-6
    return any(b[1] < omuz_y + alt_sinir * genislik for b in bilekler)


def eller_durgun(kesit: list, simdi: float, sure: float, esik: float) -> bool:
    """Son `sure` saniyede bilekler `esik` omuz genişliğinden az mı oynadı?

    Neden: canlı denemede kullanıcı "doktor"dan sonra ellerini göğüs
    hizasında tuttu, el çizgisinin altına indirmedi; kayıt 4 sn sınırına
    kadar sürdü ve sondaki bekleme yüzünden model "yatak" dedi. Doğru
    tanınan "doktor" kesitleri 2-3 sn idi. Hareket durunca işaret bitmiştir,
    ellerin nerede durduğundan bağımsız olarak.
    """
    son = np.stack([k for t, k in kesit if simdi - t <= sure])
    if len(son) < 4:
        return False
    sol, sag = son[:, 11, :2], son[:, 12, :2]
    genislik = np.nanmedian(np.linalg.norm(sol - sag, axis=1))
    if not np.isfinite(genislik) or genislik < 1e-6:
        return False
    aciklik = []
    for b in (33, 54):                                   # iki el bileği
        xy = son[:, b, :2]
        xy = xy[~np.isnan(xy).any(axis=1)]
        if len(xy) >= 3:
            aciklik.append(float((xy.max(0) - xy.min(0)).max()) / genislik)
    # Hiçbir el görünmüyorsa (eller indi) durgun say
    return (max(aciklik) < esik) if aciklik else True


class KesitTanici:
    """İşaret kesiti durum makinesi + sınıflandırma (arayüzden bağımsız).

    OpenCV penceresi (`calistir_kesit`) ve Streamlit arayüzü
    (`app/streamlit_uygulama.py`) AYNI sınıfı kullanıyor; böylece canlı
    denemede ölçülerek yapılan ayarlar (ayna ortalaması, hareketsizlikle
    bitiş, el çizgisi) iki arayüzde de birebir geçerli.

    Her kare için `adim(nokta, simdi)` çağrılır. Bir işaret bittiğinde
    sonuç sözlüğü döner, aksi halde None.
    """

    def __init__(self, model, kayit: dict, cihaz, *, guven_esigi=0.35,
                 el_alt_sinir=1.0, bitis_bekleme=0.4, on_pay=0.3,
                 en_kisa_isaret=0.5, en_uzun_isaret=4.0, durgun_sure=0.7,
                 durgun_esik=0.08, ayna_ortalama=True):
        self.model, self.kayit, self.cihaz = model, kayit, cihaz
        self.adlar = etiket_adlari(kayit)
        self.uzunluk = kayit.get("uzunluk", 64)
        self.guven_esigi = guven_esigi
        self.el_alt_sinir = el_alt_sinir
        self.bitis_bekleme = bitis_bekleme
        self.on_pay = on_pay
        self.en_kisa_isaret = en_kisa_isaret
        self.en_uzun_isaret = en_uzun_isaret
        self.durgun_sure = durgun_sure
        self.durgun_esik = durgun_esik
        self.ayna_ortalama = ayna_ortalama
        self.sifirla()

    def sifirla(self) -> None:
        self.durum = "HAZIR"
        self.on_tampon: deque = deque()   # HAZIR durumundaki son kareler (ön pay)
        self.kesit: list = []             # (zaman, nokta) KAYIT sırasında
        self.aktif_sayac = 0
        self.son_aktif = 0.0

    def adim(self, nokta, simdi: float, akis_bitti: bool = False):
        """Bir kare işle. Akış bittiyse (video sonu) nokta=None verilebilir."""
        if akis_bitti:
            if self.durum != "KAYIT" or not self.kesit:
                return None
            simdi, aktif = self.kesit[-1][0] + 1e-3, False
        else:
            aktif = el_aktif(nokta, self.el_alt_sinir)

        if self.durum == "HAZIR":
            self.on_tampon.append((simdi, nokta))
            while self.on_tampon and simdi - self.on_tampon[0][0] > self.on_pay:
                self.on_tampon.popleft()
            self.aktif_sayac = self.aktif_sayac + 1 if aktif else 0
            if self.aktif_sayac >= 3:        # tek karelik yanlış tespiti yoksay
                self.durum = "KAYIT"
                self.kesit = list(self.on_tampon)
                self.son_aktif = simdi
            return None

        # KAYIT
        if not akis_bitti:
            self.kesit.append((simdi, nokta))
        if aktif:
            self.son_aktif = simdi
        sure_isaret = simdi - self.kesit[0][0]
        durgun = (sure_isaret >= self.en_kisa_isaret + self.durgun_sure
                  and eller_durgun(self.kesit, simdi, self.durgun_sure,
                                   self.durgun_esik))
        bitti = (akis_bitti
                 or simdi - self.son_aktif > self.bitis_bekleme
                 or durgun
                 or sure_isaret > self.en_uzun_isaret)
        if not bitti:
            return None

        kesit = self.kesit
        self.durum, self.aktif_sayac = "HAZIR", 0
        self.on_tampon.clear()
        if sure_isaret < self.en_kisa_isaret:
            return None
        kareler = [k for _, k in kesit]
        olas = olasilik_hesapla(self.model, kareler, self.uzunluk, self.cihaz,
                                self.ayna_ortalama)
        sira = olas.argsort()[::-1][:3]
        ilk3 = [(self.adlar.get(int(i), str(i)), float(olas[i])) for i in sira]
        return {"ilk3": ilk3, "kesin": ilk3[0][1] >= self.guven_esigi,
                "sure": sure_isaret, "kare": len(kareler),
                "noktalar": np.stack(kareler).astype(np.float32)}


def kadraj_uygun(sonuc, sinir: float = 0.85) -> bool:
    """Kalça görüntünün yeterince içinde mi?

    Ölçüm: AUTSL'de kalça görüntü yüksekliğinin ~%79-81'inde ve dinlenen el
    kalça yanında görünüyor (%92-100 karede bulunuyor). Canlı denemede kalça
    %93'teydi; tek elle yapılan "ben" işaretinde dinlenen el HİÇ bulunamadı
    (%0) ve model "kötü" dedi. İlk sınır 0,95 bu yüzden fazla gevşekti.
    """
    if not sonuc.pose_landmarks:
        return True
    lm = sonuc.pose_landmarks.landmark
    return (lm[23].y + lm[24].y) / 2 <= sinir


def iskelet_ve_ayna(kare, sonuc, el_alt_sinir: float, iskelet: bool = True,
                    ayna: bool = True) -> None:
    """Kareye (YERİNDE) iskelet ve el çizgisini çizer, sonra aynalar.

    İskelet MediaPipe'ın gördüğü çevrilmemiş kareye çizilir; kullanıcı
    kendini aynadaki gibi görsün diye en son çevrilir.
    """
    if iskelet:
        if sonuc.pose_landmarks:
            mp_cizim.draw_landmarks(
                kare, sonuc.pose_landmarks, mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_stil.get_default_pose_landmarks_style())
        for el in (sonuc.left_hand_landmarks, sonuc.right_hand_landmarks):
            if el:
                mp_cizim.draw_landmarks(
                    kare, el, mp_holistic.HAND_CONNECTIONS,
                    landmark_drawing_spec=mp_stil.get_default_hand_landmarks_style(),
                    connection_drawing_spec=mp_stil.get_default_hand_connections_style())
    # El cizgisi: bilek bu cizginin ALTINDAYSA el dinlenmede (HAZIR).
    h, w = kare.shape[:2]
    if sonuc.pose_landmarks:
        lm = sonuc.pose_landmarks.landmark
        sol, sag = lm[11], lm[12]
        genislik = float(np.hypot(sol.x - sag.x, sol.y - sag.y))
        cizgi_y = int(((sol.y + sag.y) / 2 + el_alt_sinir * genislik) * h)
        if 0 < cizgi_y < h:
            for x0 in range(0, w, 30):
                cv2.line(kare, (x0, cizgi_y), (x0 + 15, cizgi_y), (0, 255, 255), 2)
    if ayna:
        kare[:] = cv2.flip(kare, 1)


def calistir_kesit(arg) -> dict:
    """İşareti baştan sona yakalayıp TEK seferde sınıflandıran mod (varsayılan).

    Neden: ilk canlı denemede kayan pencere (son 2 sn) işaretin yarısını ya
    da el kaldırma/indirme geçişini sınıflandırıyordu. Sonuç: "doktor"
    yapılırken önce "üzgün", sonra düşük güvenle "doktor ?"; hiç yapılmayan
    "yastık" geçiş anlarında tekrar tekrar çıktı.
    Eğitimde model her zaman TEK işaretin tamamını gördü (AUTSL videosu
    eller aşağıdayken başlar ve biter). Bu mod aynı durumu üretiyor:
      HAZIR      : eller aşağıda, tahmin yok
      KAYIT      : el kalktı; kareler biriktiriliyor (öncesinden kısa bir
                   pay da ekleniyor, çünkü AUTSL'de de el kalkışı var)
      bitiş      : el ~0,4 sn boyunca aşağıda -> kesit modele verilir
    """
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kayit = modeli_yukle(Path(arg.model), cihaz)
    adlar = etiket_adlari(kayit)
    uzunluk = kayit.get("uzunluk", 64)
    yuz_ind = dudak_indeksleri()
    print(f"[model] {kayit['model_adi']}, {kayit['sinif_adedi']} sınıf, "
          f"dizi uzunluğu {uzunluk}, cihaz {cihaz}")
    print(f"[mod] işaret kesiti: el kalkınca kayıt, inince tahmin "
          f"(en az {arg.en_kisa_isaret} sn, en çok {arg.en_uzun_isaret} sn)")

    kaynak = arg.video if arg.video else arg.kamera
    yakala = cv2.VideoCapture(kaynak)
    if not yakala.isOpened():
        sys.exit(f"[hata] Kaynak açılamadı: {kaynak}")
    video_fps = (yakala.get(cv2.CAP_PROP_FPS) or 30.0) if arg.video else None

    tanici = KesitTanici(model, kayit, cihaz, guven_esigi=arg.guven_esigi,
                         el_alt_sinir=arg.el_alt_sinir,
                         bitis_bekleme=arg.bitis_bekleme, on_pay=arg.on_pay,
                         en_kisa_isaret=arg.en_kisa_isaret,
                         en_uzun_isaret=arg.en_uzun_isaret,
                         durgun_sure=arg.durgun_sure, durgun_esik=arg.durgun_esik,
                         ayna_ortalama=arg.ayna_ortalama)
    sonuc_metni = ("", 0.0, [])       # son tanınan kelime
    cumle: list[str] = []
    sayac = {"kare": 0, "tahmin": 0}
    t_baslangic = time.perf_counter()

    with mp_holistic.Holistic(static_image_mode=False,
                              model_complexity=arg.karmasiklik,
                              smooth_landmarks=True,
                              refine_face_landmarks=False,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        while True:
            if arg.sure and time.perf_counter() - t_baslangic > arg.sure:
                break
            okundu, kare = yakala.read()
            akis_bitti = not okundu
            if akis_bitti:
                # Video bitti: kayıt sürüyorsa yarım kalan kesit yine de
                # sınıflandırılır (AUTSL kliplerinde eller son karede hâlâ
                # kalkık olabiliyor).
                olay = tanici.adim(None, 0.0, akis_bitti=True)
            else:
                if arg.ayna_girdi:
                    kare = cv2.flip(kare, 1)
                rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                sonuc = holistic.process(rgb)
                simdi = (sayac["kare"] / video_fps if video_fps
                         else time.perf_counter())
                sayac["kare"] += 1
                nokta = kareyi_cevir(sonuc, yuz_ind)
                if arg.el_izle:
                    print(f"  kare {sayac['kare']:3d} "
                          f"aktif={int(el_aktif(nokta, arg.el_alt_sinir))} "
                          f"durum={tanici.durum}")
                olay = tanici.adim(nokta, simdi)

            if olay is not None:
                ilk3, kesin = olay["ilk3"], olay["kesin"]
                sayac["tahmin"] += 1
                sonuc_metni = (ilk3[0][0] if kesin else f"{ilk3[0][0]} ?",
                               ilk3[0][1], ilk3)
                if kesin:
                    cumle = (cumle + [ilk3[0][0]])[-6:]
                if arg.kesit_kaydet:
                    # Teshis icin: canli kesitin ham noktalarini sakla
                    # (AUTSL ile kadraj/el tespiti karsilastirmasi).
                    klasor = Path(arg.kesit_kaydet)
                    klasor.mkdir(parents=True, exist_ok=True)
                    np.save(klasor / f"{sayac['tahmin']:03d}_{ilk3[0][0]}.npy",
                            olay["noktalar"])
                print(f"[{time.perf_counter()-t_baslangic:6.1f} sn] "
                      f"işaret {olay['sure']:.1f} sn, {olay['kare']} kare -> "
                      + "  ".join(f"{a} %{p*100:.0f}" for a, p in ilk3)
                      + ("" if kesin else "   (emin değil)"), flush=True)
            durum = tanici.durum
            if akis_bitti:
                break

            if not arg.penceresiz:
                kesit_ekrani_ciz(kare, sonuc, durum, sonuc_metni, cumle,
                                 sayac, t_baslangic, arg)
                cv2.imshow("TID gercek zamanli tanima", kare)
                tus = cv2.waitKey(1) & 0xFF
                if tus == ord("q"):
                    break
                if tus == ord("c"):
                    cumle, sonuc_metni = [], ("", 0.0, [])

    yakala.release()
    cv2.destroyAllWindows()
    return {"kare": sayac["kare"], "tahmin": sayac["tahmin"],
            "sure": time.perf_counter() - t_baslangic, "asama": {}}


def kesit_ekrani_ciz(kare, sonuc, durum, sonuc_metni, cumle, sayac, t0, arg):
    iskelet_ve_ayna(kare, sonuc, arg.el_alt_sinir, arg.iskelet_ciz,
                    ayna=not arg.ayna_girdi and not arg.video)
    h, w = kare.shape[:2]
    cizgi_y = -1
    if sonuc.pose_landmarks:
        lm = sonuc.pose_landmarks.landmark
        genislik = float(np.hypot(lm[11].x - lm[12].x, lm[11].y - lm[12].y))
        cizgi_y = int(((lm[11].y + lm[12].y) / 2 + arg.el_alt_sinir * genislik) * h)
    if sonuc.pose_landmarks and 0 < cizgi_y < h:
        cv2.putText(kare, "eller bu cizginin altinda (belde, gorunur) = HAZIR", (12, cizgi_y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)

    # Kadraj uyarisi. Canli teshis (26 Kasim): kullanici laptopa yakin oturunca
    # kalca kadraj disindaydi, sol el karelerin %16'sinda, sag el %52'sinde
    # bulundu; AUTSL'de iki el de %85-95 bulunuyor (kisi uzakta, eller bel
    # hizasinda gorunur). Model hep iki el gordugu icin bu fark tanimayi bozuyor.
    if not kadraj_uygun(sonuc):
        cv2.putText(kare, "GERI CEKIL: iki elin de belinde gorunsun", (12, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(kare, "GERI CEKIL: iki elin de belinde gorunsun", (12, 135),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)

    # El gostergesi: MediaPipe eli bu karede buldu mu? Canli teshiste
    # "tuvalet" denemelerinde isaret yapan el karelerin %0-28'inde bulundu ve
    # model "ozur_dilemek" dedi; "doktor"da eller %66-94 bulundu ve dogru
    # tanindi. Kullanici eli kaybolunca bunu ekranda gorsun.
    # (Ekran aynali oldugu icin kisinin sag eli ekranin sag tarafinda.)
    for i, (ad, el) in enumerate((("SOL EL", sonuc.left_hand_landmarks),
                                  ("SAG EL", sonuc.right_hand_landmarks))):
        renk = (0, 200, 0) if el else (0, 0, 255)
        x0 = 12 if i == 0 else w - 120
        cv2.rectangle(kare, (x0, 150), (x0 + 108, 180), renk, -1)
        cv2.putText(kare, ad, (x0 + 10, 172), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 2, cv2.LINE_AA)

    kelime, guven, ilk3 = sonuc_metni
    cv2.rectangle(kare, (0, 0), (w, 70), (0, 0, 0), -1)
    if kelime:
        renk = (0, 255, 0) if guven >= arg.guven_esigi else (0, 200, 255)
        cv2.putText(kare, kelime.upper(), (14, 48), cv2.FONT_HERSHEY_SIMPLEX,
                    1.3, renk, 3, cv2.LINE_AA)
        cv2.putText(kare, f"{guven*100:.0f}%", (w - 120, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, renk, 2, cv2.LINE_AA)
    # Durum rozeti: KAYIT kırmızı, HAZIR gri
    rozet_renk = (0, 0, 255) if durum == "KAYIT" else (160, 160, 160)
    cv2.circle(kare, (w - 150, 100), 9, rozet_renk, -1)
    cv2.putText(kare, "KAYIT" if durum == "KAYIT" else "HAZIR", (w - 132, 107),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, rozet_renk, 2, cv2.LINE_AA)

    fps = sayac["kare"] / max(time.perf_counter() - t0, 1e-6)
    satirlar = []
    for ad, p in ilk3[:3]:
        satirlar.append(f"  {ad:<18s} {p*100:4.0f}%")
    satirlar.append(f"FPS {fps:.1f}   tahmin {sayac['tahmin']}   "
                    f"cikis: q   cumleyi sil: c")
    for i, metin in enumerate(satirlar):
        y = h - 60 - 18 * (len(satirlar) - i)
        cv2.putText(kare, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(kare, metin, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
    # Cümle satırı (altta, büyük)
    cv2.rectangle(kare, (0, h - 50), (w, h), (40, 40, 40), -1)
    cv2.putText(kare, " ".join(c.upper() for c in cumle) or "...", (14, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# --------------------------------------------------------------- uçtan uca sınama

def video_testi(arg) -> float:
    """Etiketi bilinen test videolarını CANLI UYGULAMANIN yolundan geçirir.

    `degerlendir.py` modeli önceden çıkarılmış .npy dosyalarıyla sınıyor.
    Burada ise her video baştan okunuyor, bu dosyadaki MediaPipe ayarları ve
    `kareyi_cevir` + `pencereyi_hazirla` ile işleniyor. Doğruluk test
    sonucuna yakın çıkarsa canlı yolun eğitimle uyumlu olduğu gerçek
    videoyla da kanıtlanmış olur. Kamera gerekmez.

    Her video tek pencere olarak sınıflandırılıyor (eğitimdeki gibi
    videonun tamamı -> 64 kare).
    """
    import csv
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kayit = modeli_yukle(Path(arg.model), cihaz)
    adlar = etiket_adlari(kayit)
    uzunluk = kayit.get("uzunluk", 48)
    ters = {int(g): int(c) for c, g in kayit["sinif_eslem"].items()}
    yuz_ind = dudak_indeksleri()

    etiket_yol = PROJE_KOK / "data" / "labels" / "test_labels.csv"
    with etiket_yol.open(encoding="utf-8") as f:
        etiketler = {a: int(b) for a, b in csv.reader(f)}
    adaylar = sorted(a for a, s in etiketler.items() if s in ters)
    # Kişi ve sınıf çeşitliliği için eşit aralıklı seçim (tekrarlanabilir)
    adim = max(1, len(adaylar) // arg.video_testi)
    secilen = adaylar[::adim][:arg.video_testi]
    print(f"[sınama] {kayit['model_adi']} {kayit['sinif_adedi']} sınıf, "
          f"{len(secilen)} test videosu, ayna girdi: {arg.ayna_girdi}")

    dogru = dogru5 = 0
    t0 = time.perf_counter()
    with mp_holistic.Holistic(static_image_mode=False,
                              model_complexity=arg.karmasiklik,
                              smooth_landmarks=True,
                              refine_face_landmarks=False,
                              min_detection_confidence=0.5,
                              min_tracking_confidence=0.5) as holistic:
        for i, ad in enumerate(secilen, 1):
            holistic.reset()
            yakala = cv2.VideoCapture(
                str(PROJE_KOK / "data" / "raw" / "test" / f"{ad}_color.mp4"))
            kareler = []
            while True:
                okundu, kare = yakala.read()
                if not okundu:
                    break
                if arg.ayna_girdi:
                    kare = cv2.flip(kare, 1)
                rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                kareler.append(kareyi_cevir(holistic.process(rgb), yuz_ind))
            yakala.release()
            if not kareler:
                continue
            olas = olasilik_hesapla(model, kareler, uzunluk, cihaz,
                                    arg.ayna_ortalama)
            ilk5 = list(np.argsort(olas)[::-1][:5])
            beklenen = ters[etiketler[ad]]
            dogru += ilk5[0] == beklenen
            dogru5 += beklenen in ilk5
            if i % 10 == 0 or i == len(secilen):
                print(f"  {i:4d}/{len(secilen)}  doğruluk %{dogru/i*100:5.1f}  "
                      f"ilk-5 %{dogru5/i*100:5.1f}   "
                      f"(son: {ad} {adlar[beklenen]} -> {adlar[ilk5[0]]})",
                      flush=True)
    n = len(secilen)
    print("-" * 68)
    print(f"CANLI YOL DOĞRULUĞU: %{dogru/n*100:.1f} (ilk-5 %{dogru5/n*100:.1f}), "
          f"{n} video, {time.perf_counter()-t0:.0f} sn")
    return dogru / n


# --------------------------------------------------------------- tutarlılık

def tutarlilik_testi() -> bool:
    """Uygulamanın ön işlemesi eğitimdekiyle BİREBİR aynı mı?

    Projenin en sinsi hatası bu olurdu: eğitimde bir ön işleme, canlıda başka
    bir ön işleme. Hiçbir hata mesajı çıkmaz, program çalışır, sadece model
    hiç tanımaz ve sebebini aramak günler alır.

    Sınama: aynı yapay kare dizisi hem veri kümesinin yolundan hem
    uygulamanın yolundan geçirilip sonuçlar karşılaştırılıyor.
    """
    print("=" * 68)
    print("TUTARLILIK SINAMASI: canlı ön işleme == eğitim ön işlemesi?")
    print("=" * 68)
    rastgele = np.random.default_rng(0)
    T, P = 37, 115
    ham = rastgele.normal(0.5, 0.08, size=(T, P, 3)).astype(np.float32)
    ham[:, 11, :2] = [0.42, 0.50]
    ham[:, 12, :2] = [0.58, 0.50]
    ham[7:14, 33:54, :] = np.nan          # sol el bir süre kayıp

    # --- uygulamanın yolu
    canli = pencereyi_hazirla([ham[i] for i in range(T)], 64)

    # --- veri kümesinin yolu (AutslVeriKumesi.__getitem__ ile aynı adımlar)
    bayrak = varlik_bayraklari(ham)
    d, _ = normalize_et(ham)
    d = nan_doldur(d)
    tut = [j for j in range(d.shape[1]) if j not in BACAK]
    d = d[:, tut, :]
    oznitelik = np.concatenate([d.reshape(T, -1), bayrak], axis=1)
    egitim = zaman_ekseninde_ornekle(oznitelik, 64).astype(np.float32)

    sonuc = []
    k1 = canli.shape == egitim.shape
    print(f"  [{'TAMAM' if k1 else 'HATA'}] şekil aynı: {canli.shape} / {egitim.shape}")
    sonuc.append(k1)

    fark = float(np.abs(canli - egitim).max()) if k1 else float("inf")
    k2 = fark < 1e-6
    print(f"  [{'TAMAM' if k2 else 'HATA'}] değerler birebir aynı "
          f"(en büyük fark {fark:.2e})")
    sonuc.append(k2)

    k3 = not np.isnan(canli).any()
    print(f"  [{'TAMAM' if k3 else 'HATA'}] çıktıda NaN yok")
    sonuc.append(k3)

    # Farklı kare sayıları aynı uzunluğa inmeli (FPS bağımsızlığı)
    uzunluklar = []
    for n in (20, 37, 60, 90):
        x = pencereyi_hazirla([ham[i % T] for i in range(n)], 64)
        uzunluklar.append(x.shape)
    k4 = len({u for u in uzunluklar}) == 1 and uzunluklar[0][0] == 64
    print(f"  [{'TAMAM' if k4 else 'HATA'}] 20/37/60/90 karelik pencereler "
          f"hepsi {uzunluklar[0]} oluyor (kamera FPS'i sonucu değiştirmiyor)")
    sonuc.append(k4)

    print("-" * 68)
    hepsi = all(sonuc)
    print("SONUÇ: " + ("ön işleme tutarlı." if hepsi
                       else "TUTARSIZLIK VAR, canlı tanıma güvenilmez."))
    return hepsi


def main() -> None:
    c = argparse.ArgumentParser(description="Gerçek zamanlı TİD tanıma")
    c.add_argument("--model", type=str, default=None, help="Checkpoint (.pt) yolu")
    c.add_argument("--kamera", type=int, default=0)
    c.add_argument("--pencere-saniye", type=float, default=2.0,
                   help="Kaç saniyelik pencere sınıflandırılsın")
    c.add_argument("--tahmin-araligi", type=int, default=5,
                   help="Kaç karede bir tahmin yapılsın")
    c.add_argument("--en-az-kare", type=int, default=12,
                   help="Tahmin için penceredeki en az kare sayısı")
    c.add_argument("--yumusatma", type=int, default=3,
                   help="Son kaç tahminin ortalaması alınsın")
    # 42-50 sinifta olasilik cok adaya bolunuyor; ilk canli denemede dogru
    # kelime bile %50'nin altinda kaldi ve ekranda hep "belirsiz" yazdi.
    c.add_argument("--guven-esigi", type=float, default=0.35)
    c.add_argument("--hareket-esigi", type=float, default=0.004,
                   help="Bu değerin altında el hareketi varsa tahmin yapılmaz")
    c.add_argument("--karmasiklik", type=int, default=1, choices=[0, 1, 2])
    c.add_argument("--mod", choices=["kesit", "kayan"], default="kesit",
                   help="kesit: el kalkinca kayit, inince tahmin (varsayilan); "
                        "kayan: son N saniyeyi surekli siniflandir (ilk surum)")
    c.add_argument("--el-alt-sinir", type=float, default=1.0,
                   help="Bilek omuzun bu kadar omuz genisligi altindaysa el "
                        "dinlenmede sayilir")
    c.add_argument("--bitis-bekleme", type=float, default=0.4,
                   help="El kac saniye asagida kalinca isaret bitmis sayilsin")
    c.add_argument("--on-pay", type=float, default=0.3,
                   help="Kayda el kalkmadan onceki kac saniye eklensin")
    c.add_argument("--en-kisa-isaret", type=float, default=0.5)
    c.add_argument("--durgun-sure", type=float, default=0.7,
                   help="Eller bu kadar saniye hareketsizse isaret bitti say")
    c.add_argument("--durgun-esik", type=float, default=0.08,
                   help="Hareketsizlik esigi (omuz genisligi cinsinden)")
    c.add_argument("--ayna-ortalama", dest="ayna_ortalama", action="store_true",
                   default=True, help="Kesiti aynali haliyle de siniflandir, "
                                      "ortalamasini al (varsayilan)")
    c.add_argument("--ayna-ortalama-yok", dest="ayna_ortalama",
                   action="store_false")
    c.add_argument("--kesit-kaydet", type=str, default=None, metavar="KLASOR",
                   help="Her isaret kesitinin ham noktalarini bu klasore .npy kaydet")
    c.add_argument("--el-izle", action="store_true",
                   help="Her karede el aktif mi yazdir (ayar icin)")
    c.add_argument("--en-uzun-isaret", type=float, default=4.0)
    c.add_argument("--penceresiz", action="store_true",
                   help="Görüntü penceresi açma (hız ölçümü için)")
    c.add_argument("--iskelet-ciz", dest="iskelet_ciz", action="store_true",
                   default=True)
    c.add_argument("--iskelet-yok", dest="iskelet_ciz", action="store_false")
    c.add_argument("--sure", type=float, default=None,
                   help="Kaç saniye çalışsın (ölçüm için)")
    c.add_argument("--tutarlilik-testi", action="store_true")
    c.add_argument("--video", type=str, default=None,
                   help="Kamera yerine bu video dosyasını kullan")
    c.add_argument("--video-testi", type=int, default=None, metavar="N",
                   help="N adet AUTSL test videosunu canlı yoldan geçirip ölç")
    c.add_argument("--ayna-girdi", action="store_true",
                   help="Kareyi MediaPipe'tan ÖNCE aynala (eski davranış)")
    arg = c.parse_args()

    if arg.tutarlilik_testi:
        sys.exit(0 if tutarlilik_testi() else 1)
    if not arg.model:
        c.error("--model gerekli (ya da --tutarlilik-testi)")
    if arg.video_testi:
        video_testi(arg)
        return

    arka_plan_kisitlamasini_kapat()
    s = calistir_kesit(arg) if arg.mod == "kesit" else calistir(arg)
    print("\n" + "=" * 60)
    print("HIZ ÖLÇÜMÜ")
    print("=" * 60)
    print(f"  işlenen kare   : {s['kare']}")
    print(f"  yapılan tahmin : {s['tahmin']}")
    print(f"  süre           : {s['sure']:.1f} saniye")
    print(f"  genel hız      : {s['kare']/max(s['sure'],1e-9):.1f} kare/saniye")
    print("-" * 60)
    print("  Aşama başına toplam süre ve kare/tahmin başına ortalama:")
    for ad, t in s["asama"].items():
        bolen = s["kare"] if ad in ("kamera", "mediapipe") else max(s["tahmin"], 1)
        birim = "kare" if ad in ("kamera", "mediapipe") else "tahmin"
        print(f"    {ad:11s} {t:7.2f} s toplam   "
              f"{t/max(bolen,1)*1000:6.1f} ms/{birim}")


if __name__ == "__main__":
    main()
