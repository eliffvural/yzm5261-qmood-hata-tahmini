"""
ADIM 2b - Kendi metrik çıkarıcımızın doğrulanması.

Bug Prediction Dataset'teki Lucene metrikleri, hocanın araç listesinde de yer alan
Moose platformu ile Lucene 2.4.0 üzerinden hesaplanmıştır. Bizim aracımızın aynı
sürüm için ürettiği temel sayımları bu değerlerle karşılaştırırız:

  Bizim metrik      <->  Veri setindeki (Moose) metrik
  NOM               <->  numberOfMethods
  CIS               <->  numberOfPublicMethods
  alan_sayisi       <->  numberOfAttributes
  gizli_alan (priv.)<->  numberOfPrivateAttributes   (yalnızca yaklaşık; bizde private+protected)
  alt_tip_sayisi    <->  noc

Ölçütler: eşleşen sınıf sayısı, Spearman sıra korelasyonu, birebir aynı değer oranı.

Çalıştırma:
  .venv/bin/python proje1-hibrit/src/02b_cikarici_dogrulama.py
"""
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

KOK = Path(__file__).resolve().parents[1]
bpd = pd.read_csv(KOK / "data" / "processed" / "bpd_tum_sistemler.csv")
bpd = bpd[bpd["system"] == "lucene"].copy()
bpd["fqn"] = bpd["classname"].str.replace("::", ".", regex=False)

biz = pd.read_csv(KOK / "data" / "processed" / "qmood" / "sinif_2.4.0_tam.csv")
biz = biz[biz["ust_seviye"]]                      # veri setinde iç içe sınıf yok

es = bpd.merge(biz, on="fqn", how="inner")
# Moose yapıcıları (constructor) da metot sayar; QMOOD tanımı saymaz.
# Karşılaştırmayı adil yapmak için yapıcı eklenmiş sürümleri de raporluyoruz.
es["NOM+yapici"] = es["NOM"] + es["yapici_sayisi"]
es["CIS+yapici"] = es["CIS"] + es["public_yapici_sayisi"]
print(f"Veri setindeki Lucene sınıfı : {len(bpd)}")
print(f"Bizim bulduğumuz (üst seviye): {len(biz)}")
print(f"Eşleşen sınıf                : {len(es)}  (%{100 * len(es) / len(bpd):.1f})\n")

ciftler = [("NOM", "numberOfMethods"), ("NOM+yapici", "numberOfMethods"),
           ("CIS", "numberOfPublicMethods"), ("CIS+yapici", "numberOfPublicMethods"),
           ("alan_sayisi", "numberOfAttributes"), ("alt_tip_sayisi", "noc")]
satirlar = []
for bizim, onlarin in ciftler:
    rho, p = spearmanr(es[bizim], es[onlarin])
    birebir = (es[bizim] == es[onlarin]).mean() * 100
    satirlar.append({"bizim_metrik": bizim, "moose_metrik": onlarin,
                     "spearman_rho": round(rho, 3), "p_degeri": f"{p:.1e}",
                     "birebir_ayni_%": round(birebir, 1)})
tablo = pd.DataFrame(satirlar)
print(tablo.to_string(index=False))
tablo.to_csv(KOK / "results" / "tables" / "t4_cikarici_dogrulama.csv", index=False)

# En büyük farkların incelenmesi (neden farklı olduğunu anlamak için)
es["nom_fark"] = es["NOM"] - es["numberOfMethods"]
print("\nNOM farkı en büyük 5 sınıf:")
print(es.reindex(es["nom_fark"].abs().sort_values(ascending=False).index)
      [["fqn", "NOM", "numberOfMethods"]].head().to_string(index=False))

eslesmeyen = sorted(set(bpd["fqn"]) - set(biz["fqn"]))
print(f"\nEşleşmeyen veri seti sınıflarından örnekler ({len(eslesmeyen)}):", eslesmeyen[:8])
