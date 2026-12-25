"""
ADIM 2 - Lucene'in 10 sürümünden QMOOD tasarım metriklerini çıkarır.

Ne yapar?
  * Her sürümün çekirdek kaynak kodunu (src/java) okur, qmood.py ile her sınıfın
    metriklerini hesaplar.
  * Sınıf düzeyi sonuçları  -> data/processed/qmood/sinif_<surum>.csv
  * Sistem düzeyi 11 metrik -> results/tables/t3_qmood_tasarim_metrikleri.csv
  * Ayrıca 2.4.0 sürümünü eklentilerle (contrib) birlikte analiz eder; bu dosya
    hata veri setiyle eşleştirme (RQ3) ve doğrulama için kullanılır.

Çalıştırma (proje kök klasöründen):
  .venv/bin/python proje1-hibrit/src/02_qmood_metrik_cikar.py
"""
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qmood import kaynaklari_ayristir, metrikleri_hesapla, sistem_ozeti  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
KAYNAK = KOK / "data" / "raw" / "lucene-src"
CIKTI = KOK / "data" / "processed" / "qmood"
TABLO = KOK / "results" / "tables"

SURUMLER = ["1.9.1", "2.0.0", "2.1.0", "2.2.0", "2.3.0", "2.3.2",
            "2.4.0", "2.4.1", "2.9.0", "3.0.0"]
ARA_SURUMLER = {"2.3.2", "2.4.1"}       # hata düzeltme (patch) sürümleri


def main() -> None:
    CIKTI.mkdir(parents=True, exist_ok=True)
    TABLO.mkdir(parents=True, exist_ok=True)

    ozetler = []
    for v in SURUMLER:
        tipler, hatalar = kaynaklari_ayristir([KAYNAK / v / "src" / "java"])
        df = metrikleri_hesapla(tipler)
        df.to_csv(CIKTI / f"sinif_{v}.csv", index=False)
        oz = {"surum": v, "tur": "ara" if v in ARA_SURUMLER else "ana",
              **sistem_ozeti(df), "ayristirilamayan_dosya": len(hatalar)}
        ozetler.append(oz)
        print(f"{v:>6}: {len(df):4d} tip, {len(hatalar)} dosya ayrıştırılamadı"
              + (f"  -> {hatalar[:3]}" if hatalar else ""))

    ozet = pd.DataFrame(ozetler).set_index("surum")
    ozet.to_csv(TABLO / "t3_qmood_tasarim_metrikleri.csv")
    print("\n=== QMOOD TASARIM METRİKLERİ (sistem düzeyi) ===")
    print(ozet.round(3).to_string())

    # 2.4.0 tam sürüm (çekirdek + demo + contrib): hata veri setiyle eşleştirme için
    kokler = [KAYNAK / "2.4.0" / "src" / "java", KAYNAK / "2.4.0" / "src" / "demo"]
    contrib = sorted(p for p in (KAYNAK / "2.4.0" / "contrib").glob("**/src/java") if p.is_dir())
    tipler, hatalar = kaynaklari_ayristir(kokler + contrib)
    df = metrikleri_hesapla(tipler)
    df.to_csv(CIKTI / "sinif_2.4.0_tam.csv", index=False)
    print(f"\n2.4.0 tam (çekirdek + demo + {len(contrib)} contrib modülü): "
          f"{len(df)} tip, {len(hatalar)} dosya ayrıştırılamadı")


if __name__ == "__main__":
    main()
