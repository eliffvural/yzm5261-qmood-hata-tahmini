"""
ADIM 1 - Bug Prediction Dataset (D'Ambros vd., 2010) ön inceleme.

Ne yapar?
  * 5 sistemin (Eclipse JDT, Equinox, Lucene, Mylyn, PDE) sınıf düzeyindeki
    CK + OO metrik dosyalarını (single-version-ck-oo.csv) okur.
  * Her sistem için: sınıf sayısı, hatalı sınıf sayısı ve oranı,
    toplam / en yüksek hata sayısı gibi özet istatistikleri çıkarır.
  * Sonuçları results/tables/ altına CSV ve LaTeX tablo olarak yazar.

Çalıştırma (proje kök klasöründen):
  .venv/bin/python proje1-hibrit/src/01_veri_inceleme.py
"""
from pathlib import Path

import pandas as pd

KOK = Path(__file__).resolve().parents[1]          # proje1-hibrit/
HAM = KOK / "data" / "raw" / "bpd"
ISLENMIS = KOK / "data" / "processed"
TABLO = KOK / "results" / "tables"

SISTEMLER = {
    "eclipse": "Eclipse JDT Core",
    "equinox": "Equinox",
    "lucene": "Lucene",
    "mylyn": "Mylyn",
    "pde": "Eclipse PDE UI",
}

# Modelde kullanılacak 17 kaynak kod metriği (hata sütunları hariç)
METRIKLER = [
    "cbo", "dit", "fanIn", "fanOut", "lcom", "noc",
    "numberOfAttributes", "numberOfAttributesInherited",
    "numberOfLinesOfCode", "numberOfMethods", "numberOfMethodsInherited",
    "numberOfPrivateAttributes", "numberOfPrivateMethods",
    "numberOfPublicAttributes", "numberOfPublicMethods", "rfc", "wmc",
]


def oku(sistem: str) -> pd.DataFrame:
    """Noktalı virgülle ayrılmış ham CSV'yi temiz bir DataFrame'e çevirir."""
    df = pd.read_csv(HAM / sistem / "single-version-ck-oo.csv", sep=";",
                     skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    df["classname"] = df["classname"].str.strip()
    df.insert(0, "system", sistem)
    df["buggy"] = (df["bugs"] > 0).astype(int)      # ikili etiket: hatalı mı?
    return df


def main() -> None:
    ISLENMIS.mkdir(parents=True, exist_ok=True)
    TABLO.mkdir(parents=True, exist_ok=True)

    tum = pd.concat([oku(s) for s in SISTEMLER], ignore_index=True)
    tum.to_csv(ISLENMIS / "bpd_tum_sistemler.csv", index=False)

    ozet = (tum.groupby("system")
            .agg(sinif_sayisi=("classname", "size"),
                 hatali_sinif=("buggy", "sum"),
                 toplam_hata=("bugs", "sum"),
                 max_hata=("bugs", "max"),
                 ort_loc=("numberOfLinesOfCode", "mean"))
            .reindex(SISTEMLER.keys()))
    ozet["hatali_orani_%"] = 100 * ozet["hatali_sinif"] / ozet["sinif_sayisi"]
    ozet.index = [SISTEMLER[s] for s in ozet.index]
    ozet.loc["TOPLAM"] = [ozet["sinif_sayisi"].sum(), ozet["hatali_sinif"].sum(),
                          ozet["toplam_hata"].sum(), ozet["max_hata"].max(),
                          tum["numberOfLinesOfCode"].mean(),
                          100 * tum["buggy"].mean()]
    ozet = ozet.round(1)
    ozet.to_csv(TABLO / "t1_veri_seti_ozeti.csv")

    print("=== VERİ SETİ ÖZETİ ===")
    print(ozet.to_string())

    print("\n=== Hata sayısı dağılımı (tüm sistemler) ===")
    print(tum["bugs"].value_counts().sort_index().head(10).to_string())

    print("\n=== Eksik değer kontrolü ===")
    print("Toplam eksik hücre:", int(tum[METRIKLER + ["bugs"]].isna().sum().sum()))

    print("\n=== Metriklerin hatalı / hatasız sınıflardaki medyanı ===")
    med = tum.groupby("buggy")[METRIKLER].median().T
    med.columns = ["hatasiz_medyan", "hatali_medyan"]
    print(med.to_string())
    med.to_csv(TABLO / "t2_metrik_medyanlari.csv")


if __name__ == "__main__":
    main()
