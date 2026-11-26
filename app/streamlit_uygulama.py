"""
TİD Hastane İletişim Asistanı — Streamlit arayüzü
=================================================

Çalıştırma:
  .venv\\Scripts\\streamlit run app\\streamlit_uygulama.py

Üç sekme:
  1. Canlı tanıma : kamera, tanınan kelime, ilk 3 aday, oluşan cümle, sesli okuma
  2. Kelimeler    : modelin bildiği kelimeler ve her biri için AUTSL'den
                    örnek video (kullanıcı işareti nasıl yapacağını görsün)
  3. Sonuçlar     : kişi bağımsız test sonuçları ve karmaşıklık matrisi

Tasarım kararı: tanıma mantığı burada YENİDEN YAZILMADI. `gercek_zamanli.py`
içindeki `KesitTanici` sınıfı (işaret kesiti, ayna ortalaması, hareketsizlikle
bitiş) ve aynı ön işleme fonksiyonları kullanılıyor. OpenCV penceresi ile bu
arayüz aynı kodu çalıştırıyor; birinde ölçülen davranış ötekinde de geçerli.

Kamera döngüsü hakkında: Streamlit her etkileşimde betiği baştan çalıştırır.
"Kamera açık" anahtarı açıkken betik bir döngüde kare okuyup görüntüyü
günceller; anahtar kapatılınca (ya da bir düğmeye basılınca) Streamlit
döngüyü durdurur ve `finally` kamerayı serbest bırakır. Uygulama yerel
çalıştığı için (kamera aynı makinede) ek bir WebRTC paketine gerek yok;
`mediapipe==0.10.21` kısıtı yüzünden yeni paket eklememek de tercih edildi.
"""

from __future__ import annotations

import base64
import csv
import io
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
import torch

UYG = Path(__file__).resolve().parent
PROJE_KOK = UYG.parent
sys.path.insert(0, str(UYG))
sys.path.insert(0, str(PROJE_KOK / "src"))

import gercek_zamanli as gz                                       # noqa: E402

gz.arka_plan_kisitlamasini_kapat()   # pilde Windows süreci kısıyordu (bkz. fonksiyon)

# ASCII etiketlerin ekranda gösterilecek Türkçe yazımı
GORUNEN = {
    "ilac": "ilaç", "igne": "iğne", "yarabandi": "yara bandı",
    "gecmis_olsun": "geçmiş olsun", "uzgun": "üzgün", "aglamak": "ağlamak",
    "kotu": "kötü", "acikmak": "acıkmak", "yardim": "yardım",
    "icmek": "içmek", "yastik": "yastık", "rica_etmek": "rica etmek",
    "hayir": "hayır", "nasil": "nasıl", "yarin": "yarın",
    "tesekkur": "teşekkür", "ozur_dilemek": "özür dilemek",
    "agir": "ağır", "agabey": "ağabey", "agac": "ağaç", "akilli": "akıllı",
    "akilsiz": "akılsız", "alisveris": "alışveriş", "arkadas": "arkadaş",
    "ataturk": "Atatürk", "ayakkabi": "ayakkabı", "ayni": "aynı",
    "bahce": "bahçe", "bekar": "bekâr", "calismak": "çalışmak",
    "carsamba": "çarşamba", "catal": "çatal", "cay": "çay",
    "caydanlik": "çaydanlık", "cekic": "çekiç", "cirkin": "çirkin",
    "cocuk": "çocuk", "corba": "çorba", "cuzdan": "cüzdan",
    "degistirmek": "değiştirmek", "afiyet_olsun": "afiyet olsun",
    "bilgi_vermek": "bilgi vermek",
}
KATEGORI_ADI = {"saglik": "Sağlık", "durum": "Durum", "ihtiyac": "İhtiyaç",
                "soru_cevap": "Soru / cevap", "kisi": "Kişi",
                "nezaket": "Nezaket"}


def gorunen(ad: str) -> str:
    return GORUNEN.get(ad, ad.replace("_", " "))


# --------------------------------------------------------------- önbellekler

@st.cache_resource(show_spinner="Model yükleniyor...")
def model_yukle(yol: str):
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, kayit = gz.modeli_yukle(Path(yol), cihaz)
    return model, kayit, cihaz


@st.cache_data
def ornek_videolar() -> dict[int, list[str]]:
    """Sınıf numarası -> AUTSL eğitim videosu adları (el tespiti iyi olanlar önce)."""
    etiket: dict[int, list[str]] = {}
    with open(PROJE_KOK / "data/labels/train_labels.csv", encoding="utf-8") as f:
        for ad, s in csv.reader(f):
            etiket.setdefault(int(s), []).append(ad)
    kalite = {}
    kf = PROJE_KOK / "data/processed/train_kalite_turetilmis.csv"
    if kf.exists():
        with open(kf, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    kalite[r["ad"]] = float(r["en_az_bir_el_oran"] or 0)
                except (KeyError, ValueError):
                    pass
    for s in etiket:
        etiket[s].sort(key=lambda a: -kalite.get(a, 0))
    return etiket


@st.cache_data
def hastane_kategorileri() -> dict[int, str]:
    yol = PROJE_KOK / "data/labels/hastane_seti.csv"
    if not yol.exists():
        return {}
    with open(yol, encoding="utf-8") as f:
        return {int(r["ClassId"]): r["kategori"] for r in csv.DictReader(f)}


@st.cache_resource
def kamera(no: int) -> cv2.VideoCapture:
    """Kamera BİR kez açılıp yeniden çalıştırmalar arasında açık tutulur.

    Neden: anahtar kapatılıp açılınca (ya da bir düğmeye basılınca) Streamlit
    eski çalıştırmayı durdururken yenisi başlıyor; eski çalıştırma kamerayı
    henüz bırakmadan yenisi açmaya çalışınca "kamera açılamadı" oluyordu.
    """
    yakala = cv2.VideoCapture(no)
    for _ in range(5):                      # meşgulse kısa aralıklarla yeniden dene
        if yakala.isOpened():
            break
        time.sleep(0.5)
        yakala = cv2.VideoCapture(no)
    return yakala


def modeller() -> list[Path]:
    yollar = sorted((PROJE_KOK / "models").glob("*_en_iyi.pt"))
    # Hastane modeli varsayılan olsun (uygulamanın odağı)
    yollar.sort(key=lambda y: (0 if "hastane" in y.name else 1, y.name))
    return yollar


# Görüntüler HTML'e base64 olarak GÖMÜLÜYOR, st.image / st.video ile değil.
# Neden: streamlit 1.60'ın starlette sunucusunda medya dosyası uç noktası
# gzip katmanıyla çakışıyor ("Expected ASGI message 'http.response.start',
# but got 'http.response.body'", ilk denemede 1.662 kez). Kamera kareleri
# yarım yüklenip ekran titriyordu, örnek videolar hiç açılmıyordu. Gömülü
# görüntü WebSocket üzerinden gidiyor ve o uç noktaya hiç uğramıyor.
def resim_html(veri: bytes, mime: str, genislik: str = "100%") -> str:
    b64 = base64.b64encode(veri).decode("ascii")
    return (f"<img src='data:{mime};base64,{b64}' "
            f"style='width:{genislik};border-radius:.4rem'>")


def kare_html(kare_bgr: np.ndarray, genislik: int = 560) -> str:
    h, w = kare_bgr.shape[:2]
    if w > genislik:                        # ekrana küçük gönder; tanıma tam çözünürlükte
        kare_bgr = cv2.resize(kare_bgr, (genislik, int(h * genislik / w)))
    ok, jpg = cv2.imencode(".jpg", kare_bgr, [cv2.IMWRITE_JPEG_QUALITY, 65])
    return resim_html(jpg.tobytes(), "image/jpeg")


@st.cache_data(show_spinner="Örnek video hazırlanıyor...")
def video_gif(yol: str, boyut: int = 256) -> bytes:
    """AUTSL videosunu hareketli GIF'e çevirir (yarım hız).

    AUTSL videoları MPEG-4 Part 2 (FMP4) kodlu; tarayıcılar bu biçimi
    oynatamıyor. GIF her tarayıcıda oynar ve ek paket gerektirmez.
    """
    from PIL import Image
    yakala = cv2.VideoCapture(yol)
    kareler = []
    while True:
        ok, kare = yakala.read()
        if not ok:
            break
        kare = cv2.resize(kare, (boyut, boyut))
        # 64 renge indir: boyut ~5 kat küçülüyor, işaret yine net görünüyor
        kareler.append(Image.fromarray(cv2.cvtColor(kare, cv2.COLOR_BGR2RGB))
                       .quantize(64))
    yakala.release()
    if not kareler:
        return b""
    tampon = io.BytesIO()
    # İki karede bir kare, 133 ms: 30 FPS videonun yarım hızı, yarı boyut
    kareler = kareler[::2]
    kareler[0].save(tampon, format="GIF", save_all=True, append_images=kareler[1:],
                    duration=133, loop=0, optimize=True)
    return tampon.getvalue()


def sesli_oku(metin: str) -> None:
    """Tarayıcının konuşma sentezi ile Türkçe okur (internet gerekmez)."""
    guvenli = json.dumps(metin)
    components.html(f"""<script>
        const s = new SpeechSynthesisUtterance({guvenli});
        s.lang = 'tr-TR'; s.rate = 0.9;
        window.parent.speechSynthesis.cancel();
        window.parent.speechSynthesis.speak(s);
        </script>""", height=0)


# --------------------------------------------------------------- sayfa

st.set_page_config(page_title="TİD Hastane İletişim Asistanı", page_icon="🤟",
                   layout="wide")
ss = st.session_state
ss.setdefault("cumle", [])
ss.setdefault("gecmis", [])          # (saat, kelime, güven, kesin)
ss.setdefault("son", None)           # son tanıma sonucu

with st.sidebar:
    st.header("Ayarlar")
    secenek = modeller()
    if not secenek:
        st.error("models/ klasöründe model yok.")
        st.stop()
    model_yol = st.selectbox("Model", secenek, format_func=lambda y: y.stem.replace("_en_iyi", ""))
    model, kayit, cihaz = model_yukle(str(model_yol))
    st.caption(f"{kayit['model_adi']} · {kayit['sinif_adedi']} kelime · "
               f"doğrulama %{kayit.get('dogrulama_dogrulugu', 0)*100:.1f} · {cihaz}")
    kamera_no = st.number_input("Kamera numarası", 0, 5, 0)
    guven_esigi = st.slider("Güven eşiği", 0.10, 0.90, 0.35, 0.05,
                            help="En güçlü adayın olasılığı bunun altındaysa "
                                 "kelime 'emin değil' sayılır ve cümleye eklenmez.")
    el_alt_sinir = st.slider("El çizgisi (omuz genişliği)", 0.5, 2.0, 1.0, 0.1,
                             help="Bilek sarı çizginin altındaysa el dinlenmede sayılır.")
    ayna_ortalama = st.checkbox("Ayna ortalaması", True,
                                help="İşaret aynalanmış hâliyle de sınıflandırılır; "
                                     "sağ/sol el farkını giderir (solak kullanıcılar).")
    iskelet = st.checkbox("İskeleti çiz", True)
    st.divider()
    st.markdown("**Kullanım**\n"
                "1. Kameradan ~2 m uzakta dur; kalçan görünsün.\n"
                "2. Dinlenirken ellerin kalça yanında, GÖRÜNÜR dursun "
                "(tek elle işaret yaparken diğer el de görünmeli).\n"
                "3. Elini kaldır, işareti bir kez yap.\n"
                "4. Ellerini indir ya da yarım saniye kıpırdatma.")

st.title("🤟 TİD Hastane İletişim Asistanı")
st.caption("Türk İşaret Dili kelimelerini kameradan tanıyıp yazıya ve sese çevirir. "
           "Derin öğrenme (Transformer) + MediaPipe iskelet noktaları, AUTSL veri seti.")

sekme_canli, sekme_kelime, sekme_sonuc = st.tabs(
    ["📷 Canlı tanıma", "📖 Kelimeler", "📊 Sonuçlar"])

# --------------------------------------------------------------- 2. kelimeler

with sekme_kelime:
    kategoriler = hastane_kategorileri()
    adlar = gz.etiket_adlari(kayit)
    gercek = {int(c): int(g) for c, g in kayit["sinif_eslem"].items()}
    st.subheader(f"Modelin bildiği {len(adlar)} kelime")
    gruplar: dict[str, list[tuple[int, str]]] = {}
    for cikis, ad in sorted(adlar.items(), key=lambda x: x[1]):
        k = kategoriler.get(gercek[cikis], "diger")
        gruplar.setdefault(k, []).append((gercek[cikis], ad))
    sutunlar = st.columns(max(1, min(3, len(gruplar))))
    for i, (k, liste) in enumerate(gruplar.items()):
        with sutunlar[i % len(sutunlar)]:
            st.markdown(f"**{KATEGORI_ADI.get(k, 'Kelimeler')}**")
            st.write(", ".join(gorunen(a) for _, a in liste))
    st.divider()
    st.subheader("İşaret nasıl yapılır?")
    secim = st.selectbox("Kelime seç", sorted(adlar.values(), key=gorunen),
                         format_func=gorunen)
    sinif = next(g for c, g in gercek.items() if adlar[c] == secim)
    ornekler = ornek_videolar().get(sinif, [])
    if ornekler:
        v1, v2 = st.columns(2)
        for sutun, ad in zip((v1, v2), ornekler[:2]):
            yol = PROJE_KOK / "data/raw/train" / f"{ad}_color.mp4"
            with sutun:
                if yol.exists():
                    gif = video_gif(str(yol))
                    st.markdown(resim_html(gif, "image/gif"), unsafe_allow_html=True)
                    st.caption(f"{gorunen(secim)} — {ad.split('_')[0]} (yarım hız)")
                else:
                    st.info(f"Video yok: {yol.name}")
        st.caption("Videodaki kişi sana bakıyor: onun sağ eli ekranın solunda. "
                   "Ayna gibi taklit etmen sorun değil, ayna ortalaması bunu tolere ediyor.")

# --------------------------------------------------------------- 3. sonuçlar

with sekme_sonuc:
    st.subheader("Kişi bağımsız test sonuçları")
    st.caption("Test setindeki 6 kişi eğitimde hiç görülmedi.")
    satirlar = []
    for oz in sorted((PROJE_KOK / "reports").glob("*_test_ozet.json")):
        d = json.loads(oz.read_text(encoding="utf-8"))
        satirlar.append({"model": oz.name.replace("_test_ozet.json", ""),
                         "kelime": d["sinif"], "örnek": d["ornek"],
                         "doğruluk %": round(d["dogruluk"] * 100, 2),
                         "ilk-5 %": round(d["top5"] * 100, 2),
                         "makro F1": d["makro_f1"],
                         "rastgele %": round(d["rastgele"] * 100, 2)})
    if satirlar:
        st.dataframe(satirlar, hide_index=True)
    secili = model_yol.stem.replace("_en_iyi", "")
    ozet = PROJE_KOK / "reports" / f"{secili}_test_ozet.json"
    if ozet.exists():
        d = json.loads(ozet.read_text(encoding="utf-8"))
        c1, c2, c3 = st.columns(3)
        c1.metric("Test doğruluğu", f"%{d['dogruluk']*100:.1f}")
        c2.metric("İlk-5 doğruluk", f"%{d['top5']*100:.1f}")
        c3.metric("Makro F1", f"{d['makro_f1']:.3f}")
        st.markdown("**Kişi bazında doğruluk**")
        st.bar_chart({k: v * 100 for k, v in d["kisi_dogruluk"].items()})
        png = PROJE_KOK / "reports" / f"{secili}_test_karmasiklik.png"
        if png.exists():
            st.markdown(resim_html(png.read_bytes(), "image/png", "70%"),
                        unsafe_allow_html=True)
            st.caption("Karmaşıklık matrisi (test)")
    else:
        st.info(f"{secili} için test sonucu yok: "
                f"python src\\degerlendir.py --model {model_yol.relative_to(PROJE_KOK)}")

# --------------------------------------------------------------- 1. canlı

with sekme_canli:
    sol, sag = st.columns([3, 2])
    with sol:
        acik = st.toggle("Kamera açık", value=False)
        goruntu = st.empty()
        uyari = st.empty()
    with sag:
        durum_yeri = st.empty()
        kelime_yeri = st.empty()
        aday_yeri = st.empty()
        st.markdown("##### Cümle")
        cumle_yeri = st.empty()
        d1, d2 = st.columns(2)
        if d1.button("🔊 Sesli oku", use_container_width=True) and ss.cumle:
            sesli_oku(" ".join(gorunen(k) for k in ss.cumle))
        if d2.button("🗑️ Cümleyi sil", use_container_width=True):
            ss.cumle, ss.son = [], None
        gecmis_yeri = st.empty()
        bilgi_yeri = st.empty()

    def sag_paneli_ciz(durum: str, sol_el: bool, sag_el: bool, fps: float) -> None:
        rozet = ("🔴 **KAYIT** — işaret kaydediliyor" if durum == "KAYIT"
                 else "⚪ **HAZIR** — elini kaldırıp işareti yap")
        durum_yeri.markdown(
            f"{rozet}<br>{'🟩' if sol_el else '🟥'} sol el &nbsp; "
            f"{'🟩' if sag_el else '🟥'} sağ el &nbsp; · FPS {fps:.1f}",
            unsafe_allow_html=True)
        son = ss.son
        if son is None:
            kelime_yeri.markdown("<h1 style='color:#888'>—</h1>", unsafe_allow_html=True)
            aday_yeri.empty()
        else:
            renk = "#1a9e3a" if son["kesin"] else "#e08a00"
            ek = "" if son["kesin"] else " ?"
            kelime_yeri.markdown(
                f"<h1 style='color:{renk};margin-bottom:0'>"
                f"{gorunen(son['ilk3'][0][0]).upper()}{ek}</h1>"
                f"<span style='color:{renk}'>güven %{son['ilk3'][0][1]*100:.0f}</span>",
                unsafe_allow_html=True)
            aday_yeri.markdown("".join(
                f"<div style='margin:.25rem 0'>{gorunen(ad)} %{p*100:.0f}"
                f"<div style='background:rgba(128,128,128,.2);border-radius:4px'>"
                f"<div style='width:{p*100:.0f}%;height:10px;background:{renk};"
                f"border-radius:4px'></div></div></div>"
                for ad, p in son["ilk3"]), unsafe_allow_html=True)
        cumle_yeri.markdown(
            f"<div style='font-size:1.8rem;font-weight:600;padding:.4rem .8rem;"
            f"background:rgba(128,128,128,.12);border-radius:.5rem;min-height:3rem'>"
            f"{' '.join(gorunen(k).upper() for k in ss.cumle) or '...'}</div>",
            unsafe_allow_html=True)
        if ss.gecmis:
            gecmis_yeri.markdown("**Son tanınanlar**  \n" + "  \n".join(
                f"`{t}` {gorunen(k)} %{g*100:.0f}{'' if ke else ' (emin değil)'}"
                for t, k, g, ke in reversed(ss.gecmis[-6:])))

    if not acik:
        kamera.clear()                      # anahtar kapalı: kamerayı bırak (ışık sönsün)
        sag_paneli_ciz("HAZIR", False, False, 0.0)
        goruntu.info("Kamerayı başlatmak için **Kamera açık** anahtarını aç.")
    else:
        tanici = gz.KesitTanici(model, kayit, cihaz, guven_esigi=guven_esigi,
                                el_alt_sinir=el_alt_sinir,
                                ayna_ortalama=ayna_ortalama)
        yuz_ind = gz.dudak_indeksleri()
        yakala = kamera(int(kamera_no))
        if not yakala.isOpened():
            kamera.clear()                  # bir dahaki denemede yeniden açılsın
            goruntu.error(f"Kamera açılamadı (numara {kamera_no}). Başka bir "
                          f"program (Zoom, Teams, kamera uygulaması) kamerayı "
                          f"kullanıyor olabilir; kapatıp anahtarı yeniden aç.")
            st.stop()
        t0, kare_say, son_panel, son_kare = time.perf_counter(), 0, 0.0, 0.0
        olcum = {"mediapipe": 0.0, "gosterim": 0.0, "kare": 0, "t": time.perf_counter(),
                 "sol": 0, "sag": 0, "aktif": 0, "omuz": [], "kalca": []}
        try:
            with gz.mp_holistic.Holistic(static_image_mode=False, model_complexity=1,
                                         smooth_landmarks=True,
                                         refine_face_landmarks=False,
                                         min_detection_confidence=0.5,
                                         min_tracking_confidence=0.5) as holistic:
                while True:
                    okundu, kare = yakala.read()
                    if not okundu:
                        kamera.clear()
                        goruntu.error("Kameradan görüntü alınamıyor. Anahtarı "
                                      "kapatıp yeniden aç.")
                        break
                    rgb = cv2.cvtColor(kare, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    t_mp = time.perf_counter()
                    sonuc = holistic.process(rgb)
                    olcum["mediapipe"] += time.perf_counter() - t_mp
                    olcum["kare"] += 1
                    kare_say += 1
                    nokta = gz.kareyi_cevir(sonuc, yuz_ind)
                    # Teshis: el bulundu mu, el "aktif" mi, kadraj
                    olcum["sol"] += sonuc.left_hand_landmarks is not None
                    olcum["sag"] += sonuc.right_hand_landmarks is not None
                    olcum["aktif"] += gz.el_aktif(nokta, el_alt_sinir)
                    if not np.isnan(nokta[11, 0]) and not np.isnan(nokta[12, 0]):
                        olcum["omuz"].append(float(np.linalg.norm(nokta[11, :2] - nokta[12, :2])))
                        olcum["kalca"].append(float(np.nanmean(nokta[[23, 24], 1])))
                    olay = tanici.adim(nokta, time.perf_counter())
                    if olay is not None:
                        ilk3, kesin = olay["ilk3"], olay["kesin"]
                        # Teshis kaydi (sunucu gunlugu + kesit noktalari)
                        fps_simdi = kare_say / max(time.perf_counter() - t0, 1e-6)
                        print(f"[st] isaret {olay['sure']:.1f} sn, {olay['kare']} kare, "
                              f"FPS {fps_simdi:.1f} -> "
                              + "  ".join(f"{a} %{p*100:.0f}" for a, p in ilk3)
                              + ("" if kesin else "  (emin degil)"), flush=True)
                        klasor = PROJE_KOK / "reports" / "canli_kesitler_st"
                        klasor.mkdir(parents=True, exist_ok=True)
                        np.save(klasor / f"{time.strftime('%H%M%S')}_{ilk3[0][0]}.npy",
                                olay["noktalar"])
                        ss.son = {"ilk3": ilk3, "kesin": kesin}
                        ss.gecmis.append((time.strftime("%H:%M:%S"), ilk3[0][0],
                                          ilk3[0][1], kesin))
                        if kesin:
                            ss.cumle = (ss.cumle + [ilk3[0][0]])[-8:]

                    # Görüntüyü ekrana saniyede en fazla ~10 kez gönder. Her kareyi
                    # göndermek tarayıcıyı boğuyordu: ölçülen FPS 2,4'e düştü ve
                    # bir "ben" işaretinden 6-15 kare kaldı (AUTSL'de ~60).
                    # Tanıma yine HER kareyi işliyor; sadece çizim seyreltiliyor.
                    t_g = time.perf_counter()
                    if t_g - son_kare >= 0.1:
                        gz.iskelet_ve_ayna(kare, sonuc, el_alt_sinir, iskelet, ayna=True)
                        goruntu.markdown(kare_html(kare), unsafe_allow_html=True)
                        son_kare = t_g
                    olcum["gosterim"] += time.perf_counter() - t_g
                    if time.perf_counter() - olcum["t"] > 5:
                        n = max(olcum["kare"], 1)
                        gecen = time.perf_counter() - olcum["t"]
                        print(f"[st-hiz] FPS {n/gecen:.1f}  mediapipe "
                              f"{olcum['mediapipe']/n*1000:.0f} ms  | sol el %{olcum['sol']/n*100:.0f}"
                              f"  sag el %{olcum['sag']/n*100:.0f}  aktif %{olcum['aktif']/n*100:.0f}"
                              f"  omuz {np.median(olcum['omuz']) if olcum['omuz'] else float('nan'):.2f}"
                              f"  kalca {np.median(olcum['kalca']) if olcum['kalca'] else float('nan'):.2f}"
                              f"  durum {tanici.durum}", flush=True)
                        olcum.update(mediapipe=0.0, gosterim=0.0, kare=0, sol=0, sag=0,
                                     aktif=0, omuz=[], kalca=[], t=time.perf_counter())
                    if not gz.kadraj_uygun(sonuc):
                        uyari.warning("⬅️ **Geri çekil**: kalçan ve dinlenen ellerin "
                                      "görüntüde olsun. Tek elle işaret yaparken "
                                      "diğer el de görünmeli (model hep iki el gördü).")
                    else:
                        uyari.empty()
                    # Sağ paneli her karede değil, ~5 kez/sn ya da sonuç gelince çiz
                    simdi = time.perf_counter()
                    if olay is not None or simdi - son_panel > 0.2:
                        sag_paneli_ciz(tanici.durum,
                                       sonuc.left_hand_landmarks is not None,
                                       sonuc.right_hand_landmarks is not None,
                                       kare_say / max(simdi - t0, 1e-6))
                        son_panel = simdi
        except Exception as hata:            # beklenmeyen hata ekranda görünsün
            goruntu.error(f"Hata: {hata}")
            raise
