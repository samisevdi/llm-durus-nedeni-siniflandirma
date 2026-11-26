# LLM Destekli CNC Duruş Nedeni Sınıflandırma ve Pareto Analizi

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KULLANICI_ADI/REPO_ADI/blob/main/durus_analizi_colab.ipynb)

Serbest metin olarak girilen CNC duruş kayıtlarını bir LLM ile 7 duruş nedenine sınıflandıran, sonucu basit bir anahtar kelime yöntemiyle karşılaştıran ve duruş süresine göre Pareto analizi yapan mini bir proje.

> **Önemli:** Bu projede kullanılan veri **sentetiktir**. Gerçek bir fabrikadan alınmamıştır; gerçekçi saha dilini taklit etmek için Python ile üretilmiştir (`python proje.py uret`, seed = 42). Aşağıdaki sonuçlar bu veri setine aittir ve gerçek fabrika verisindeki performansı göstermez.

## Problem

Operatörler duruş nedenini serbest metin olarak yazar ("servo alarmi verdi", "hammadde gec geldi, opr bosta bekledi", "tezgah çalışmıyor"). Bu notları elle kategorilemek hem uzun sürer hem de kişiden kişiye değişir. Kategoriler olmadan "duruşların büyük kısmını hangi neden yaratıyor?" sorusu (Pareto) cevaplanamaz.

## Veri

- 300 kayıt, 6 CNC tezgâhı (CNC-01..06), 3 vardiya, 60 iş günü
- Sütunlar: `kayit_id, tarih, makine, vardiya, serbest_metin, sure_dk, gercek_kategori`
- 7 kategori: Makine Arızası, Malzeme Bekleme, Ayar/Kalıp Değişimi, Kalite Sorunu, Planlı Bakım, Personel Eksikliği, Diğer
- Gerçekçilik için: Türkçe karakter kaybı, küçük harf, kısaltma ("opr"), yazım hatası ve kayıtların yaklaşık %30'unda çok nedenli ya da belirsiz ifadeler
- `gercek_kategori` sütunu **yalnızca doğruluk ölçümü** içindir, LLM'e verilmemiştir

## Yöntem

1. **Veri üretimi:** `proje.py uret`
2. **Baseline:** Veriye bakılmadan yazılmış basit anahtar kelime kuralları (`proje.py baseline`)
3. **LLM sınıflandırma:** Kayıtlar 50'şerlik 6 pakete bölünüp aynı prompt ile bir LLM'e verildi (`proje.py batch`), cevaplar birleştirildi (`proje.py birlestir`)
4. **Analiz:** Doğruluk, kategori bazında kesinlik/duyarlılık/F1, karışıklık matrisi ve Pareto (`proje.py analiz`)

<details>
<summary>Kullanılan prompt</summary>

```
Sen bir üretim süreçleri analistisin. Aşağıdaki CNC tezgâhı duruş kayıtlarını, serbest metne bakarak
şu kategorilerden TAM OLARAK BİRİNE ata:

{kategoriler}

Kurallar:
- Metinde birden fazla neden geçiyorsa duruşun ASIL (tetikleyici) nedenini seç.
- Metin neden hakkında bilgi vermiyorsa "Diğer" seç.
- Yazım hatalarını ve Türkçe karakter eksikliklerini yok say.
- Çıktı SADECE CSV satırları olsun: kayit_id,kategori  (başlık satırı yok, açıklama yok, kategori adını listedeki gibi yaz).

Kayıtlar (kayit_id | metin):
{kayitlar}
```
</details>

## Kullanılan araçlar ve şeffaflık

- Kod ve prompt **Claude ile birlikte geliştirilmiştir.**
- İlk denemede sınıflandırmayı veriyi tasarlayan Claude oturumu yaptı ve sonuç %100 çıktı. Oturum doğru etiketleri bildiği için bu ölçüm **güvenilir kabul edilmedi.**
- Raporlanan sonuç, **bağımsız bir ChatGPT oturumunda** (Kasım 2026) aynı prompt ve aynı kayıtlarla yapılan sınıflandırmadır.
- Python (pandas, numpy, matplotlib), Google Colab.

## Sonuçlar

| Yöntem | Doğruluk (n = 300) |
|---|---|
| Anahtar kelime (baseline) | %60,0 |
| LLM (bağımsız ChatGPT oturumu) | %96,0 (288/300) |

**Baseline:** Anahtar kelime bulamadığı her kaydı "Diğer"e atar. Makine Arızası duyarlılığı 0,30, "Diğer" kesinliği 0,23'tür. Bu yüzden baseline ile yapılan Pareto'da en büyük kayıp yanlışlıkla "Diğer" çıkar.

**LLM:** Malzeme Bekleme, Ayar/Kalıp Değişimi, Planlı Bakım ve Personel Eksikliği kategorilerinin hepsi doğru. Makine Arızası: kesinlik 0,88, duyarlılık 1,00. Kalite Sorunu: duyarlılık 0,93. Diğer: kesinlik 0,86, duyarlılık 0,68.

### Hata analizi (12 hata)

- **9 kayıt:** "tezgah çalışmıyor" ve "elektrik kesintisi" gibi nedeni belirtmeyen kayıtlar Makine Arızası'na atandı (gerçek etiket: Diğer). Bir kısmı etiketleme belirsizliğidir, "çalışmıyor" makul olarak arıza çağrıştırır.
- **3 kayıt:** "kalite kontrol numune ölçümü için durdu" kayıtları Diğer'e atandı (gerçek etiket: Kalite Sorunu).
- **Örüntü:** Model en çok nedeni yazılmamış ve belirsiz kayıtlarda yanılıyor.

### Pareto (LLM tahminiyle)

| Neden | Süre (dk) | Pay | Kümülatif |
|---|---|---|---|
| Makine Arızası | 8.771 | %48,5 | %48,5 |
| Malzeme Bekleme | 3.112 | %17,2 | %65,7 |
| Ayar/Kalıp Değişimi | 2.180 | %12,0 | %77,7 |
| Planlı Bakım | 1.524 | %8,4 | %86,1 |
| Kalite Sorunu | 1.442 | %8,0 | %94,1 |
| Personel Eksikliği | 630 | %3,5 | %97,6 |
| Diğer | 437 | %2,4 | %100,0 |

Toplam duruş: 18.096 dk (301,6 saat). İlk üç neden toplamın %77,7'sini oluşturuyor.

![Pareto](sonuclar/pareto.png)

![Karışıklık matrisi (LLM)](sonuclar/karisiklik_tahmin_llm.png)

## Sınırlılıklar

- Veri sentetik; gerçek sahadaki dağınıklık ve operatörler arası tutarsızlık daha fazla olur.
- Etiketler şablondan üretildi, insan etiketleyiciler arası uyum ölçülmedi.
- Tek model, tek prompt, tek ölçüm; LLM çıktıları çalıştırmadan çalıştırmaya değişebilir.
- Model güven skoru vermiyor, "emin değilim" diyemiyor.
- Kategori ayrıntı düzeyi tek seviyeli: "Makine Arızası" altında planlı sarf değişimi ile plansız bileşen arızası ayrılmıyor.

## Sonraki adımlar

- Gerçek veriden 200–300 kaydı iki kişiyle elle etiketleyip etiketleyici uyumunu ölçmek, LLM'i bu etiketlere karşı değerlendirmek
- Makine Arızası için alt kategoriler (sarf değişimi, elektronik, mekanik, hidrolik) tanımlayıp iki seviyeli yapıyla yeniden ölçmek
- Belirsiz kayıtları insana yönlendirmek
- Gerçek veride gizlilik: şirket verisini halka açık araçlara vermemek, anonimleştirme ya da onaylı araç kullanmak

## Nasıl çalıştırılır

**Google Colab (önerilen):** Yukarıdaki "Open In Colab" düğmesiyle `durus_analizi_colab.ipynb` dosyasını açıp hücreleri sırayla çalıştırın.

**Yerelde:**

```
pip install -r requirements.txt
python proje.py uret
python proje.py baseline
python proje.py batch
# batch_paketleri/ içindeki her paketi bir LLM'e verin, cevapları veri/llm_cevaplar.csv dosyasına kaydedin
python proje.py birlestir
python proje.py analiz
```

## Dosya yapısı

```
├── README.md
├── requirements.txt
├── proje.py                      # veri üretimi, baseline, paketler, birleştirme, analiz
├── durus_analizi_colab.ipynb     # Colab not defteri
├── veri/
│   ├── durus_kayitlari.csv       # sentetik veri + tahminler
│   └── llm_cevaplar.csv          # LLM cevapları
├── batch_paketleri/              # LLM'e verilen prompt paketleri
└── sonuclar/                     # grafikler, özet ve Power BI için çıktı
```
