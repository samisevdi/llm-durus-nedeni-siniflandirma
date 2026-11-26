"""
LLM Destekli Üretim Duruş Nedeni Sınıflandırma ve Pareto Analizi
================================================================
Adımlar (sırayla çalıştır):
  python proje.py uret      -> sentetik duruş kaydı verisi üretir (veri/durus_kayitlari.csv)
  python proje.py baseline  -> anahtar kelime tabanlı basit sınıflandırıcıyı çalıştırır (karşılaştırma için)
  python proje.py batch     -> Claude/ChatGPT'ye yapıştırılacak prompt + kayıt paketlerini hazırlar
  python proje.py birlestir -> LLM cevaplarını (veri/llm_cevaplar.csv) ana tabloya ekler
  python proje.py analiz    -> doğruluk, karışıklık matrisi, Pareto grafiği ve özet üretir

NOT: Veri SENTETİKTİR (gerçekçi ama kurgusal). README'de bu açıkça belirtilmiştir.
"""
import re
import sys
import random
from pathlib import Path

import numpy as np
import pandas as pd

VERI = Path("veri")
SONUC = Path("sonuclar")
BATCH = Path("batch_paketleri")
ANA_CSV = VERI / "durus_kayitlari.csv"
LLM_CSV = VERI / "llm_cevaplar.csv"

KATEGORILER = [
    "Makine Arızası",
    "Malzeme Bekleme",
    "Ayar/Kalıp Değişimi",
    "Kalite Sorunu",
    "Planlı Bakım",
    "Personel Eksikliği",
    "Diğer",
]

# ----------------------------------------------------------------------------
# 1) SENTETİK VERİ ÜRETİMİ
# ----------------------------------------------------------------------------
SABLONLAR = {
    "Makine Arızası": [
        "{m} spindle motoru aşırı ısındı durdu",
        "{m} servo alarmı verdi, elektrikçi bekleniyor",
        "{m} hidrolik yağ kaçırıyor makine durdu",
        "{m} eksen sürücü hatası, tekrar tekrar durdu",
        "{m} soğutma pompası arızalandı",
        "{m} kontrol paneli dondu reset atıldı",
        "{m} takım değiştirici sıkıştı",
        "{m} mil rulmanı ses yapıyor, arıza",
        "{m} alarm 2001 verdi, makine kilitlendi",
        "{m} sürekli ısınıyor, teknik servis çağrıldı",
        "{m} kesici takım kırıldı, mil ucu hasar gördü",
        "{m} garip ses geliyor, usta baktı durdurdu",
        "{m} yağ basıncı düştü, ustabaşı müdahale etti",
    ],
    "Malzeme Bekleme": [
        "{m} hammadde gelmedi depoda bekleniyor",
        "{m} için bar stok bitti, ikmal bekleniyor",
        "{m} malzeme sevkiyatı gecikti, iş durdu",
        "{m} yarı mamul önceki istasyondan gelmedi",
        "{m} kesici uç stokta yok, tedarik bekleniyor",
        "{m} paletler hazır değil forklift bekleniyor",
        "{m} ham parça gelmedi, bekleme",
        "{m} tedarikçiden gelen çubuklar daha ulaşmadı",
        "{m} iş emri için gerekli parçalar hazır değil",
        "{m} depodan çıkış yapılmadı, iş başlayamadı",
        "{m} sevk irsaliyesi bekleniyor, iş yok",
    ],
    "Ayar/Kalıp Değişimi": [
        "{m} yeni iş için kalıp değişimi yapıldı",
        "{m} setup ve ilk parça ayarı",
        "{m} takım ofset ayarı yapıldı",
        "{m} fikstür değişimi ve sıfır noktası ayarı",
        "{m} program değişikliği ve parça ayarı",
        "{m} ürün geçişi nedeniyle ayar",
        "{m} yeni sipariş için hazırlık ve ayar",
        "{m} farklı ölçülü parçaya geçiş, takımlar yenilendi",
        "{m} yeni modele geçildi, program yüklendi ve denendi",
        "{m} mengene çeneleri değiştirildi, sıfırlama yapıldı",
    ],
    "Kalite Sorunu": [
        "{m} ilk parça ölçü dışı çıktı, kalite onayı bekleniyor",
        "{m} yüzey pürüzlülüğü tutmadı, kalite kontrol çağrıldı",
        "{m} kalite kontrol numune ölçümü için durdu",
        "{m} hatalı parça tespit edildi, parti ayrıştırıldı",
        "{m} tolerans dışı ölçü, kalite müdahalesi",
        "{m} çapak sorunu nedeniyle kalite durdurdu",
        "{m} üretilen parçalar şablona uymadı, müdür onayı bekleniyor",
        "{m} ölçü kontrolünde sapma görüldü, üretim durduruldu",
        "{m} numune uygunsuz çıktı, parti bekletildi",
    ],
    "Planlı Bakım": [
        "{m} planlı bakım yapıldı",
        "{m} haftalık yağlama ve filtre değişimi",
        "{m} periyodik bakım, soğutma sıvısı değişimi",
        "{m} aylık bakım kontrolü",
        "{m} koruyucu bakım planı gereği duruş",
        "{m} yıllık revizyon programı kapsamında durdu",
        "{m} bakım ekibi takvime göre kontrol yaptı",
    ],
    "Personel Eksikliği": [
        "{m} operatör yok, vardiya eksik",
        "{m} operatör izinli yerine kimse atanmadı",
        "{m} operatör mola uzadı makine boşta",
        "{m} vardiya devrinde operatör gelmedi",
        "{m} operatör eğitimde iş başında kimse yok",
        "{m} makineyi kullanacak eleman bulunamadı",
        "{m} personel hastalandı, yerine atama yapılmadı",
        "{m} vardiya amiri olmadığı için iş başlamadı",
    ],
    "Diğer": [
        "{m} elektrik kesintisi",
        "{m} tatbikat nedeniyle genel durma",
        "{m} temizlik için durduruldu",
        "{m} sebebi belirtilmedi durdu",
        "{m} kısa süreli duruş",
        "{m} duruş, detay girilmedi",
        "{m} bilinmeyen nedenle dakikalarca bekledi",
    ],
}

# Birden fazla nedeni içeren, daha zor kayıtlar -> etiket = asıl neden
ZOR_KAYITLAR = [
    ("{m} kalıp değişimi sonrası ölçü tutmadı, kalite bekleniyor", "Kalite Sorunu"),
    ("{m} servo alarmı, operatör de yoktu, bakım bekleniyor", "Makine Arızası"),
    ("{m} malzeme gelmeyince ayar yapıldı ama iş yine durdu, malzeme bekleniyor", "Malzeme Bekleme"),
    ("{m} bakım sırasında yağ kaçağı görüldü, makine kapatıldı", "Makine Arızası"),
    ("{m} ayar yapıldı fakat ilk parça ölçü dışı, kalite onayı alınamadı", "Kalite Sorunu"),
    ("{m} operatör eksikliği nedeniyle planlı bakım ertelendi, makine boşta", "Personel Eksikliği"),
    ("{m} durdu kontrol edildi", "Diğer"),
    ("{m} tezgah çalışmıyor", "Diğer"),
    ("{m} program yükleme ve ayar, ardından kalıp ısınma beklendi", "Ayar/Kalıp Değişimi"),
    ("{m} hammadde geç geldi, operatör boşta bekledi", "Malzeme Bekleme"),
]

AGIRLIK = {  # kayıt sıklığı
    "Makine Arızası": 0.22, "Malzeme Bekleme": 0.20, "Ayar/Kalıp Değişimi": 0.20,
    "Kalite Sorunu": 0.12, "Planlı Bakım": 0.10, "Personel Eksikliği": 0.10, "Diğer": 0.06,
}
SURE_ORT = {  # ortalama duruş süresi (dk) -> Pareto'da arızanın ağırlığı öne çıkar
    "Makine Arızası": 95, "Malzeme Bekleme": 45, "Ayar/Kalıp Değişimi": 35,
    "Kalite Sorunu": 32, "Planlı Bakım": 60, "Personel Eksikliği": 25, "Diğer": 15,
}
ASCII_TR = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")


def bozdur(metin, rng):
    """Gerçek saha notlarını taklit etmek için küçük harf, Türkçe karakter kaybı, yazım hatası."""
    if rng.random() < 0.35:
        metin = metin.translate(ASCII_TR)
    if rng.random() < 0.30:
        metin = metin.lower()
    if rng.random() < 0.15:
        metin = metin.replace("operatör", "opr").replace("operator", "opr")
    if rng.random() < 0.10 and len(metin) > 12:
        i = rng.randrange(3, len(metin) - 3)
        metin = metin[:i] + metin[i + 1:]  # tek harf düşür
    return metin


def uret(n=300, seed=42):
    rng = random.Random(seed)
    nrng = np.random.default_rng(seed)
    makineler = [f"CNC-{i:02d}" for i in range(1, 7)]
    vardiyalar = ["Gündüz", "Akşam", "Gece"]
    tarihler = pd.date_range("2026-08-03", periods=60, freq="B")
    kat, p = zip(*AGIRLIK.items())

    satirlar = []
    for i in range(1, n + 1):
        m = rng.choice(makineler)
        if rng.random() < 0.30:  # %30 zor/çok nedenli kayıt
            sablon, etiket = rng.choice(ZOR_KAYITLAR)
        else:
            etiket = nrng.choice(kat, p=p)
            sablon = rng.choice(SABLONLAR[etiket])
        metin = bozdur(sablon.format(m=m), rng)
        sure = int(max(5, nrng.lognormal(np.log(SURE_ORT[etiket]), 0.55)))
        satirlar.append({
            "kayit_id": i,
            "tarih": rng.choice(list(tarihler)).date(),
            "makine": m,
            "vardiya": rng.choice(vardiyalar),
            "serbest_metin": metin,
            "sure_dk": sure,
            "gercek_kategori": etiket,  # sadece değerlendirme içindir
        })
    df = pd.DataFrame(satirlar).sort_values(["tarih", "kayit_id"]).reset_index(drop=True)
    VERI.mkdir(exist_ok=True)
    df.to_csv(ANA_CSV, index=False, encoding="utf-8-sig")
    print(f"{len(df)} sentetik kayıt üretildi -> {ANA_CSV}")
    print(df.head(8).to_string(index=False))


# ----------------------------------------------------------------------------
# 2) BASELINE: ANAHTAR KELİME SINIFLANDIRICI
# ----------------------------------------------------------------------------
def katla(s):
    return str(s).translate(ASCII_TR).lower()


KURALLAR = [  # genel amaçlı, veriye bakmadan yazılmış basit kelime listesi; ilk eşleşen kazanır
    ("Makine Arızası", r"ariza|alarm|hata"),
    ("Planlı Bakım", r"bakim"),
    ("Kalite Sorunu", r"kalite|olcu"),
    ("Malzeme Bekleme", r"malzeme|hammadde|stok"),
    ("Ayar/Kalıp Değişimi", r"ayar|kalip|setup"),
    ("Personel Eksikliği", r"operator|personel"),
]


def baseline_tahmin(metin):
    t = katla(metin)
    for kat, desen in KURALLAR:
        if re.search(desen, t):
            return kat
    return "Diğer"


def baseline():
    df = pd.read_csv(ANA_CSV)
    df["tahmin_baseline"] = df["serbest_metin"].apply(baseline_tahmin)
    df.to_csv(ANA_CSV, index=False, encoding="utf-8-sig")
    acc = (df["tahmin_baseline"] == df["gercek_kategori"]).mean()
    print(f"Baseline (anahtar kelime) doğruluğu: %{acc*100:.1f}")


# ----------------------------------------------------------------------------
# 3) LLM İÇİN PROMPT PAKETLERİ
# ----------------------------------------------------------------------------
PROMPT = """Sen bir üretim süreçleri analistisin. Aşağıdaki CNC tezgâhı duruş kayıtlarını, serbest metne bakarak
şu kategorilerden TAM OLARAK BİRİNE ata:

{kategoriler}

Kurallar:
- Metinde birden fazla neden geçiyorsa duruşun ASIL (tetikleyici) nedenini seç.
- Metin neden hakkında bilgi vermiyorsa "Diğer" seç.
- Yazım hatalarını ve Türkçe karakter eksikliklerini yok say.
- Çıktı SADECE CSV satırları olsun: kayit_id,kategori  (başlık satırı yok, açıklama yok, kategori adını listedeki gibi yaz).

Kayıtlar (kayit_id | metin):
{kayitlar}
"""


def batch(boyut=50):
    df = pd.read_csv(ANA_CSV)
    BATCH.mkdir(exist_ok=True)
    kat_metni = "\n".join(f"- {k}" for k in KATEGORILER)
    parcalar = [df.iloc[i:i + boyut] for i in range(0, len(df), boyut)]
    for no, parca in enumerate(parcalar, 1):
        kayit_metni = "\n".join(f"{r.kayit_id} | {r.serbest_metin}" for r in parca.itertuples())
        (BATCH / f"paket_{no}.txt").write_text(
            PROMPT.format(kategoriler=kat_metni, kayitlar=kayit_metni), encoding="utf-8")
    print(f"{len(parcalar)} paket hazırlandı -> {BATCH}/")
    print("Her paket dosyasının TAMAMINI Claude'a yapıştır, dönen CSV satırlarını veri/llm_cevaplar.csv dosyasına ekle.")


# ----------------------------------------------------------------------------
# 4) LLM CEVAPLARINI BİRLEŞTİR
# ----------------------------------------------------------------------------
def birlestir():
    df = pd.read_csv(ANA_CSV)
    satirlar = []
    for ln in LLM_CSV.read_text(encoding="utf-8").splitlines():
        ln = ln.strip().strip("`")
        if not ln or ln.lower().startswith("kayit_id") or "," not in ln:
            continue
        kid, kat = ln.split(",", 1)
        satirlar.append((int(kid.strip()), kat.strip()))
    cevap = pd.DataFrame(satirlar, columns=["kayit_id", "tahmin_llm"]).drop_duplicates("kayit_id", keep="last")
    gecersiz = cevap[~cevap["tahmin_llm"].isin(KATEGORILER)]
    if len(gecersiz):
        print("UYARI: Geçersiz kategori adları (elle düzelt):")
        print(gecersiz.to_string(index=False))
        cevap = cevap[cevap["tahmin_llm"].isin(KATEGORILER)]
    df = df.drop(columns=["tahmin_llm"], errors="ignore").merge(cevap, on="kayit_id", how="left")
    eksik = df["tahmin_llm"].isna().sum()
    df.to_csv(ANA_CSV, index=False, encoding="utf-8-sig")
    print(f"Birleştirildi. LLM cevabı eksik kayıt sayısı: {eksik}")
    if eksik < len(df):
        d = df.dropna(subset=["tahmin_llm"])
        print(f"LLM doğruluğu: %{(d['tahmin_llm'] == d['gercek_kategori']).mean()*100:.1f}")


# ----------------------------------------------------------------------------
# 5) ANALİZ: DOĞRULUK + PARETO
# ----------------------------------------------------------------------------
def metrikler(y, p):
    rows = []
    for k in KATEGORILER:
        tp = ((p == k) & (y == k)).sum()
        fp = ((p == k) & (y != k)).sum()
        fn = ((p != k) & (y == k)).sum()
        prec = tp / (tp + fp) if tp + fp else 0
        rec = tp / (tp + fn) if tp + fn else 0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
        rows.append((k, prec, rec, f1, int((y == k).sum())))
    return pd.DataFrame(rows, columns=["Kategori", "Kesinlik", "Duyarlılık", "F1", "Destek"])


def analiz():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.read_csv(ANA_CSV)
    SONUC.mkdir(exist_ok=True)
    yontemler = [c for c in ("tahmin_baseline", "tahmin_llm") if c in df.columns and df[c].notna().any()]
    ozet = [f"Toplam kayıt: {len(df)}  |  Toplam duruş: {df['sure_dk'].sum()} dk ({df['sure_dk'].sum()/60:.1f} saat)\n"]

    for y in yontemler:
        d = df.dropna(subset=[y])
        acc = (d[y] == d["gercek_kategori"]).mean()
        ozet.append(f"[{y}] Doğruluk: %{acc*100:.1f}  (n={len(d)})")
        ozet.append(metrikler(d["gercek_kategori"], d[y]).round(2).to_string(index=False) + "\n")

        cm = pd.crosstab(d["gercek_kategori"], d[y]).reindex(index=KATEGORILER, columns=KATEGORILER, fill_value=0)
        fig, ax = plt.subplots(figsize=(8, 6.5))
        ax.imshow(cm.values, cmap="Blues")
        ax.set_xticks(range(len(KATEGORILER)), KATEGORILER, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(KATEGORILER)), KATEGORILER, fontsize=8)
        for i in range(len(KATEGORILER)):
            for j in range(len(KATEGORILER)):
                ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
        ax.set_xlabel("Tahmin"); ax.set_ylabel("Gerçek")
        ax.set_title(f"Karışıklık Matrisi – {y} (doğruluk %{acc*100:.1f})")
        fig.tight_layout(); fig.savefig(SONUC / f"karisiklik_{y}.png", dpi=150); plt.close(fig)

    # Pareto: LLM varsa LLM, yoksa baseline tahminiyle
    kaynak = "tahmin_llm" if "tahmin_llm" in yontemler else (yontemler[0] if yontemler else "gercek_kategori")
    d = df.dropna(subset=[kaynak])
    p = d.groupby(kaynak)["sure_dk"].sum().sort_values(ascending=False)
    kum = p.cumsum() / p.sum() * 100
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.bar(p.index, p.values, color="#1f4e79")
    ax.set_ylabel("Toplam duruş süresi (dk)")
    ax.tick_params(axis="x", rotation=30)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    ax2 = ax.twinx()
    ax2.plot(p.index, kum.values, color="#c0392b", marker="o")
    ax2.axhline(80, color="gray", ls="--", lw=0.8)
    ax2.set_ylim(0, 105); ax2.set_ylabel("Kümülatif %")
    ax.set_title(f"Duruş Nedenleri Pareto Analizi (kaynak: {kaynak})")
    fig.tight_layout(); fig.savefig(SONUC / "pareto.png", dpi=150); plt.close(fig)

    ozet.append(f"Pareto kaynağı: {kaynak}")
    ozet.append(pd.DataFrame({"Toplam dk": p, "Pay %": (p / p.sum() * 100).round(1), "Kümülatif %": kum.round(1)}).to_string())
    top = p.index[0]
    ozet.append(f"\nEn büyük kayıp nedeni: {top} (toplam duruşun %{p.iloc[0]/p.sum()*100:.1f}'i)")

    # Makine ve vardiya kırılımı (Power BI için de kullanılır)
    d.pivot_table(index="makine", columns=kaynak, values="sure_dk", aggfunc="sum", fill_value=0)\
        .to_csv(SONUC / "makine_kirilimi.csv", encoding="utf-8-sig")
    d.to_csv(SONUC / "powerbi_veri.csv", index=False, encoding="utf-8-sig")

    (SONUC / "ozet.txt").write_text("\n".join(ozet), encoding="utf-8")
    print("\n".join(ozet))
    print(f"\nGrafikler ve tablolar -> {SONUC}/")


if __name__ == "__main__":
    komutlar = {"uret": uret, "baseline": baseline, "batch": batch, "birlestir": birlestir, "analiz": analiz}
    if len(sys.argv) < 2 or sys.argv[1] not in komutlar:
        print(__doc__)
        sys.exit(1)
    komutlar[sys.argv[1]]()
