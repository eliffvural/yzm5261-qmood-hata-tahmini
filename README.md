# Nesneye Dayalı Kalite Niteliklerinin Evrimi ve Hata Eğilimi ile İlişkisi

**Apache Lucene üzerinde QMOOD ve makine öğrenmesi tabanlı hibrit bir inceleme**

YZM 5261 Yazılım Ölçütlerinde İleri Konular dersi dönem projesi · Elif Vural, Emre Taş

📄 Rapor: [`report/main.pdf`](report/main.pdf)

## Araştırma soruları

| | Soru | Yöntem |
|---|---|---|
| **Soru 1** | Lucene’in QMOOD kalite nitelikleri 10 sürümde (1.9.1–3.0.0) nasıl değişti? | Kendi QMOOD çıkarıcımız, 6 nitelik, TQI, boyuttan arındırma, katkı analizi |
| **Soru 2** | Sınıf metrikleriyle hatalı sınıflar ne kadar iyi tahmin edilebilir? | 7 sınıflandırıcı, SMOTE, 5×5 çapraz doğrulama, Friedman–Nemenyi, SHAP |
| **Soru 3** | QMOOD’un düşük puan verdiği sınıflar daha çok hata içeriyor mu? | Sınıf düzeyi QMOOD ↔ hata sayısı, LOC sabit tutularak kısmi korelasyon |

## Başlıca bulgular

- **Soru 1:** TQI 4,01 → 4,67 arttı. Ancak katkı analizi artışın büyük ölçüde sistemin büyümesinden geldiğini gösterdi: boyuttan arındırılmış TQI 4,01 → 3,76’ya düştü. Anlaşılırlık tutarlı biçimde azaldı (ρ = −0,91; p = 0,002).
- **Soru 2:** En iyi model Rastgele Orman (MCC = 0,351; AUC = 0,787), ancak ilk beş model arasında istatistiksel fark yok. Hiçbir hata tahmin etmeyen taban model 0,806 accuracy aldığı için başarı MCC ve AUC ile ölçüldü. En belirleyici metrikler bağlaşım (fanOut) ve boyut.
- **Soru 3:** Anlaşılırlık, sınıf büyüklüğü kontrol edildikten sonra da hatalarla anlamlı biçimde ilişkili (kısmi ρ = −0,165; q < 0,001). TQI ise büyüklük kontrol edilince ilişkisini yitiriyor.
- **Pratik karşılık:** Sınıflar Anlaşılırlığa göre sıralanıp kodun ilk %20’si incelendiğinde hataların %41’i bulunuyor (rastgele %20, LOC %10, eğitilmiş LR modeli %34). Anlaşılırlık hiçbir eğitim verisi gerektirmiyor.

## Klasör yapısı

```
src/                 Analiz betikleri (numara sırasıyla çalıştırılır)
data/processed/      Birleştirilmiş veri ve sınıf düzeyi QMOOD metrikleri
results/tables/      Üretilen tablolar (t1–t25)
results/figures/     Üretilen grafikler (PDF ve PNG)
report/              LaTeX rapor (ders şablonu, IEEEtran) ve PDF çıktısı
presentation/        Sunumun kaynak dosyaları
```

## Çalıştırma

Python 3.11 ile:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

macOS’ta XGBoost ve LightGBM için `brew install libomp` gerekir.

```bash
bash src/00_veri_indir.sh              # Bug Prediction Dataset ve 10 Lucene sürümünü indirir
python src/01_veri_inceleme.py         # Veri seti özeti
python src/02_qmood_metrik_cikar.py    # QMOOD metriklerini kaynak koddan çıkarır
python src/02b_cikarici_dogrulama.py   # Çıkarıcıyı Moose değerleriyle doğrular
python src/03_kalite_nitelikleri.py    # Soru 1: kalite nitelikleri, TQI, katkı analizi
python src/04_hata_tahmini.py          # Soru 2: makine öğrenmesi deneyleri
python src/04b_istatistik_shap.py      # Soru 2: istatistiksel testler ve SHAP
python src/05_qmood_hata_iliskisi.py   # Soru 3: QMOOD ile hata ilişkisi
python src/06_onceliklendirme.py       # Test önceliklendirme (emek duyarlı değerlendirme)
```

Tüm rastgele işlemlerde tohum 42 kullanıldığından tablolar ve grafikler aynı şekilde yeniden üretilir.

## Kullanılan açık kaynak veriler

- **Bug Prediction Dataset:** M. D’Ambros, M. Lanza, R. Robbes, “An extensive comparison of bug prediction approaches,” MSR 2010. https://bug.inf.usi.ch
- **Apache Lucene** kaynak kodu (sürüm etiketleri 1.9.1–3.0.0): https://github.com/apache/lucene
