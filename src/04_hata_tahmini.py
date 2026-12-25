"""
ADIM 4 - Makine öğrenmesi ile hata tahmini (RQ2).

Soru: Sınıfların kaynak kod metriklerinden (17 CK+OO metriği) o sınıfın hatalı olup
olmayacağını ne kadar iyi tahmin edebiliriz?

Deney tasarımı
  * Veri: Bug Prediction Dataset, 5 sistem, 5371 sınıf. Etiket: bugs > 0 -> hatalı (1).
  * Ön işleme: log(1+x) dönüşümü (metrikler çok sağa çarpık) + standartlaştırma.
  * Dengesizlik: SMOTE (yalnızca EĞİTİM katlarına uygulanır -> veri sızıntısı yok).
    Her model SMOTE'lu ve SMOTE'suz olarak iki kez denenir.
  * Modeller: Çoğunluk sınıfı (taban çizgisi), Lojistik Regresyon, Karar Ağacı, KNN,
    Rastgele Orman, XGBoost, LightGBM, CatBoost.
  * Senaryo A - Proje içi (WPDP): her sistemde 5 kat x 5 tekrar tabakalı çapraz doğrulama
    (25 ölçüm / model / sistem). Bütün modeller aynı katları kullanır (eşli karşılaştırma).
  * Senaryo B - Projeler arası (CPDP): 4 sistemle eğit, kalan 1 sistemde test et.
  * Başarı ölçütleri: Accuracy (yanıltıcılığını göstermek için), Precision, Recall, F1,
    MCC, ROC-AUC.

Çıktılar: results/tables/t10..t13, data/processed/ml_wpdp_kat_sonuclari.csv

Çalıştırma (yaklaşık 2-4 dakika):
  .venv/bin/python proje1-hibrit/src/04_hata_tahmini.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[1]
VERI = KOK / "data" / "processed" / "bpd_tum_sistemler.csv"
TABLO = KOK / "results" / "tables"
ISLENMIS = KOK / "data" / "processed"
TOHUM = 42

METRIKLER = [
    "cbo", "dit", "fanIn", "fanOut", "lcom", "noc", "numberOfAttributes",
    "numberOfAttributesInherited", "numberOfLinesOfCode", "numberOfMethods",
    "numberOfMethodsInherited", "numberOfPrivateAttributes", "numberOfPrivateMethods",
    "numberOfPublicAttributes", "numberOfPublicMethods", "rfc", "wmc",
]
SISTEMLER = {"eclipse": "Eclipse JDT", "equinox": "Equinox", "lucene": "Lucene",
             "mylyn": "Mylyn", "pde": "Eclipse PDE"}

# Hiperparametreler: makul varsayılanlar (ayar yapılmadı; raporda kısıt olarak belirtilecek)
MODELLER = {
    "Çoğunluk (taban)": lambda: DummyClassifier(strategy="most_frequent"),
    "Lojistik Regresyon": lambda: LogisticRegression(max_iter=2000),
    "Karar Ağacı": lambda: DecisionTreeClassifier(random_state=TOHUM),
    "KNN": lambda: KNeighborsClassifier(n_neighbors=5),
    "Rastgele Orman": lambda: RandomForestClassifier(n_estimators=300, random_state=TOHUM, n_jobs=1),
    "XGBoost": lambda: XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=4,
                                     subsample=0.8, colsample_bytree=0.8, random_state=TOHUM,
                                     n_jobs=1, eval_metric="logloss"),
    "LightGBM": lambda: LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                                       random_state=TOHUM, n_jobs=1, verbose=-1),
    "CatBoost": lambda: CatBoostClassifier(iterations=300, depth=4, random_seed=TOHUM,
                                           verbose=0, thread_count=1),
}


def boru_hatti(model_adi: str, smote: bool) -> Pipeline:
    """log1p -> standartlaştırma -> [SMOTE] -> model. SMOTE yalnızca fit sırasında çalışır."""
    adimlar = [("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler())]
    if smote:
        adimlar.append(("smote", SMOTE(random_state=TOHUM)))
    adimlar.append(("model", MODELLER[model_adi]()))
    return Pipeline(adimlar)


def olc(y_gercek, y_tahmin, y_olasilik) -> dict:
    return {
        "Accuracy": accuracy_score(y_gercek, y_tahmin),
        "Precision": precision_score(y_gercek, y_tahmin, zero_division=0),
        "Recall": recall_score(y_gercek, y_tahmin, zero_division=0),
        "F1": f1_score(y_gercek, y_tahmin, zero_division=0),
        "MCC": matthews_corrcoef(y_gercek, y_tahmin),
        "AUC": roc_auc_score(y_gercek, y_olasilik),
    }


def bir_kat(sistem, model_adi, smote, kat_no, X, y, egitim, test) -> dict:
    bh = boru_hatti(model_adi, smote)
    bh.fit(X[egitim], y[egitim])
    olasilik = bh.predict_proba(X[test])[:, 1]
    return {"sistem": sistem, "model": model_adi, "smote": smote, "kat": kat_no,
            **olc(y[test], (olasilik >= 0.5).astype(int), olasilik)}


def main() -> None:
    df = pd.read_csv(VERI)
    gorevler = []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=TOHUM)

    # ---------------- Senaryo A: proje içi (WPDP)
    for s in SISTEMLER:
        d = df[df["system"] == s]
        X, y = d[METRIKLER].to_numpy(float), d["buggy"].to_numpy()
        for k, (eg, te) in enumerate(cv.split(X, y)):
            for m in MODELLER:
                for smote in ([False] if m.startswith("Çoğunluk") else [False, True]):
                    gorevler.append(delayed(bir_kat)(s, m, smote, k, X, y, eg, te))
    print(f"Proje içi deney: {len(gorevler)} model eğitimi çalıştırılıyor...")
    kat = pd.DataFrame(Parallel(n_jobs=-1)(gorevler))
    kat.to_csv(ISLENMIS / "ml_wpdp_kat_sonuclari.csv", index=False)

    olcutler = ["Accuracy", "Precision", "Recall", "F1", "MCC", "AUC"]
    # Sistem x model x smote ortalamaları
    ort = kat.groupby(["sistem", "model", "smote"])[olcutler].mean().round(3)
    ort.to_csv(TABLO / "t10_wpdp_sistem_model_sonuclari.csv")
    # Genel özet: 5 sistemin ortalaması
    genel = (kat.groupby(["model", "smote"])[olcutler].mean()
             .sort_values("MCC", ascending=False).round(3))
    genel.to_csv(TABLO / "t11_wpdp_genel_ozet.csv")
    print("\n=== PROJE İÇİ (WPDP) - 5 sistemin ortalaması ===")
    print(genel.to_string())

    # ---------------- Senaryo B: projeler arası (CPDP), SMOTE'lu
    print("\nProjeler arası deney çalıştırılıyor...")
    cpdp_gorev = []
    for hedef in SISTEMLER:
        eg_d, te_d = df[df["system"] != hedef], df[df["system"] == hedef]
        for m in MODELLER:
            if m.startswith("Çoğunluk"):
                continue

            def calis(m=m, hedef=hedef, eg_d=eg_d, te_d=te_d):
                bh = boru_hatti(m, smote=True)
                bh.fit(eg_d[METRIKLER].to_numpy(float), eg_d["buggy"].to_numpy())
                p = bh.predict_proba(te_d[METRIKLER].to_numpy(float))[:, 1]
                return {"hedef": hedef, "model": m,
                        **olc(te_d["buggy"].to_numpy(), (p >= 0.5).astype(int), p)}
            cpdp_gorev.append(delayed(calis)())
    cpdp = pd.DataFrame(Parallel(n_jobs=-1)(cpdp_gorev))
    cpdp.round(3).to_csv(TABLO / "t12_cpdp_sonuclari.csv", index=False)

    # WPDP (SMOTE'lu) ile karşılaştırma
    wp = kat[kat["smote"]].groupby(["sistem", "model"])[["AUC", "MCC"]].mean()
    wp.index.names = ["hedef", "model"]
    kars = cpdp.set_index(["hedef", "model"])[["AUC", "MCC"]].join(wp, lsuffix="_cpdp", rsuffix="_wpdp")
    kars.round(3).to_csv(TABLO / "t13_cpdp_wpdp_karsilastirma.csv")
    print("\n=== PROJELER ARASI (CPDP) vs PROJE İÇİ (WPDP) - modellere göre ortalama ===")
    print(kars.groupby("model").mean().sort_values("MCC_cpdp", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
