"""
ADIM 5 - QMOOD kalite nitelikleri ile hatalar arasındaki ilişki (RQ3).

Soru: QMOOD'un "kalitesiz" dediği sınıflar gerçekten daha çok hata içeriyor mu?
      Ve QMOOD, hata tahminine klasik CK metriklerinin ötesinde bilgi katıyor mu?

Veri: Lucene 2.4.0. Bizim çıkardığımız sınıf düzeyi QMOOD metrikleri (02_ adımı) ile
      Bug Prediction Dataset'teki hata sayıları sınıf adıyla eşleştirilir (644 sınıf).

Yöntem
  1) Sınıf düzeyi kalite nitelikleri:
       * DSC ve NOH sistem düzeyi metriklerdir, tek sınıf için tanımsızdır -> formüllerden
         çıkarılır (RQ1'deki "boyuttan arındırılmış" sürümle aynı mantık).
       * Eksik değerler (alanı olmayan sınıfta DAM, parametresiz sınıfta CAM) medyanla doldurulur.
       * Normalizasyon: yüzdelik sıra (0-1). Metrikler çok çarpık olduğundan sıra tabanlı
         normalizasyon uç değerlere dayanıklıdır. Sağlamlık için z-skor(log1p) ile tekrarlanır.
  2) Spearman korelasyonu (nitelik/metrik <-> hata sayısı) + Benjamini-Hochberg düzeltmesi.
  3) Kısmi Spearman korelasyonu: sınıf büyüklüğü (LOC) sabit tutulduğunda ilişki kalıyor mu?
     (El Emam vd. 2001: "sınıf büyüklüğünün karıştırıcı etkisi")
  4) Hatalı / hatasız sınıf karşılaştırması: Mann-Whitney U + Cliff's delta.
  5) Tahmin değeri: farklı özellik kümeleriyle RF ve LR (SMOTE, 5x5 CV):
       yalnızca LOC | QMOOD nitelikleri | QMOOD metrikleri | CK+OO (17) | CK+OO + QMOOD

Çalıştırma:
  .venv/bin/python proje1-hibrit/src/05_qmood_hata_iliskisi.py
"""
from pathlib import Path
import importlib.util
import sys
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from scipy.stats import mannwhitneyu, pearsonr, spearmanr, t as t_dagilim, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import matthews_corrcoef, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stil  # noqa: E402
from stil import plt, MAVI, TURUNCU, MUREKKEP, IKINCIL, SOLUK, EKSEN  # noqa: E402

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[1]
TABLO = KOK / "results" / "tables"
SEKIL = KOK / "results" / "figures"
TOHUM = 42

_spec = importlib.util.spec_from_file_location("kn", Path(__file__).parent / "03_kalite_nitelikleri.py")
kn = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kn)
_spec = importlib.util.spec_from_file_location("ht", Path(__file__).parent / "04_hata_tahmini.py")
ht = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ht)

QMOOD_METRIK = ["ANA", "DAM", "DCC", "CAM", "MOA", "MFA", "NOP", "CIS", "NOM"]
NITELIKLER = list(kn.FORMULLER)


def veri_hazirla() -> pd.DataFrame:
    bpd = pd.read_csv(KOK / "data" / "processed" / "bpd_tum_sistemler.csv")
    bpd = bpd[bpd["system"] == "lucene"].copy()
    bpd["fqn"] = bpd["classname"].str.replace("::", ".", regex=False)
    q = pd.read_csv(KOK / "data" / "processed" / "qmood" / "sinif_2.4.0_tam.csv")
    q = q[q["ust_seviye"]]
    return bpd.merge(q, on="fqn", how="inner")


def nitelik_hesapla(df: pd.DataFrame, yontem: str = "sira") -> pd.DataFrame:
    m = df[QMOOD_METRIK].copy()
    m = m.fillna(m.median())
    if yontem == "sira":
        norm = m.rank(pct=True)
    else:  # z-skor(log1p)
        lm = np.log1p(m)
        norm = (lm - lm.mean()) / lm.std()
    return pd.DataFrame({ad: sum(w * norm[k] for k, w in f.items() if k not in ("DSC", "NOH"))
                         for ad, f in kn.FORMULLER.items()}).assign(
        TQI=lambda d: d[NITELIKLER].sum(axis=1))


def bh_duzeltme(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg: çoklu test nedeniyle p değerlerini düzeltir."""
    p = np.asarray(p, float)
    n = len(p)
    sira = np.argsort(p)
    q = np.empty(n)
    onceki = 1.0
    for i in range(n - 1, -1, -1):
        onceki = min(onceki, p[sira[i]] * n / (i + 1))
        q[sira[i]] = onceki
    return q


def kismi_spearman(x, y, z):
    """z (ör. LOC) sabit tutulduğunda x ile y arasındaki Spearman korelasyonu."""
    rx, ry, rz = (pd.Series(v).rank().to_numpy() for v in (x, y, z))
    ex = rx - np.polyval(np.polyfit(rz, rx, 1), rz)
    ey = ry - np.polyval(np.polyfit(rz, ry, 1), rz)
    r, _ = pearsonr(ex, ey)
    n = len(x)
    tval = r * np.sqrt((n - 3) / max(1e-12, 1 - r ** 2))
    return r, 2 * t_dagilim.sf(abs(tval), n - 3)


def cliffs_delta(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return ((a[:, None] > b[None, :]).sum() - (a[:, None] < b[None, :]).sum()) / (len(a) * len(b))


def main() -> None:
    df = veri_hazirla()
    nit = nitelik_hesapla(df, "sira")
    nit_z = nitelik_hesapla(df, "z")
    df = pd.concat([df, nit], axis=1)
    loc = df["numberOfLinesOfCode"]
    print(f"Eşleşen sınıf: {len(df)}, hatalı: {df['buggy'].sum()} (%{100 * df['buggy'].mean():.1f})")

    # ---------------------------------------------------- 2-4) İlişki analizleri
    satirlar = []
    for ad in QMOOD_METRIK + NITELIKLER + ["TQI"]:
        x = df[ad].fillna(df[ad].median())
        r, p = spearmanr(x, df["bugs"])
        rk, pk = kismi_spearman(x, df["bugs"], loc)
        r_loc, _ = spearmanr(x, loc)
        hatali, hatasiz = x[df["buggy"] == 1], x[df["buggy"] == 0]
        _, p_mw = mannwhitneyu(hatali, hatasiz)
        satir = {"degisken": ad, "tur": "metrik" if ad in QMOOD_METRIK else "nitelik",
                 "rho_hata": r, "p": p, "rho_LOC_ile": r_loc,
                 "kismi_rho_LOC_sabit": rk, "p_kismi": pk,
                 "medyan_hatali": hatali.median(), "medyan_hatasiz": hatasiz.median(),
                 "cliffs_delta": cliffs_delta(hatali, hatasiz), "p_mannwhitney": p_mw}
        if ad in nit_z:
            satir["rho_hata_zskor_normalizasyon"] = spearmanr(nit_z[ad], df["bugs"])[0]
        satirlar.append(satir)
    iliski = pd.DataFrame(satirlar)
    for sutun in ["p", "p_kismi", "p_mannwhitney"]:
        iliski[sutun.replace("p", "q", 1) + "_BH"] = bh_duzeltme(iliski[sutun])
    iliski = iliski.round(4)
    iliski.to_csv(TABLO / "t20_qmood_hata_iliskisi.csv", index=False)
    r_loc_hata = spearmanr(loc, df["bugs"])[0]
    print(f"\nReferans: LOC ile hata sayısı arasında Spearman ρ = {r_loc_hata:.3f}")
    print("\n=== QMOOD <-> hata sayısı (Spearman), LOC sabit tutularak kısmi korelasyon ===")
    print(iliski[["degisken", "rho_hata", "q_BH", "rho_LOC_ile", "kismi_rho_LOC_sabit",
                  "q_kismi_BH", "cliffs_delta"] + (["rho_hata_zskor_normalizasyon"])].to_string(index=False))

    # ---------------------------------------------------- 5) Tahmin değeri
    CK = ht.METRIKLER
    kumeler = {
        "Yalnızca LOC": ["numberOfLinesOfCode"],
        "QMOOD nitelikleri (6)": NITELIKLER,
        "QMOOD metrikleri (9)": QMOOD_METRIK,
        "CK+OO metrikleri (17)": CK,
        "CK+OO + QMOOD (26)": CK + QMOOD_METRIK,
    }
    X_tum = df[list(dict.fromkeys(sum(kumeler.values(), [])))]
    y = df["buggy"].to_numpy()
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=TOHUM)
    modeller = {
        "Rastgele Orman": lambda: RandomForestClassifier(n_estimators=300, random_state=TOHUM, n_jobs=-1),
        "Lojistik Regresyon": lambda: LogisticRegression(max_iter=2000),
    }
    sonuc = []
    for k, (eg, te) in enumerate(cv.split(X_tum, y)):
        for kume, ozellik in kumeler.items():
            for mad, mf in modeller.items():
                adimlar = [("doldur", SimpleImputer(strategy="median"))]
                if kume != "QMOOD nitelikleri (6)":          # nitelikler negatif olabilir
                    adimlar.append(("log", FunctionTransformer(np.log1p)))
                adimlar += [("olcek", StandardScaler()), ("smote", SMOTE(random_state=TOHUM)),
                            ("model", mf())]
                bh = Pipeline(adimlar).fit(X_tum.iloc[eg][ozellik], y[eg])
                p = bh.predict_proba(X_tum.iloc[te][ozellik])[:, 1]
                sonuc.append({"kat": k, "kume": kume, "model": mad,
                              "AUC": roc_auc_score(y[te], p),
                              "MCC": matthews_corrcoef(y[te], (p >= 0.5).astype(int))})
    sonuc = pd.DataFrame(sonuc)
    ozet = sonuc.groupby(["model", "kume"])[["AUC", "MCC"]].agg(["mean", "std"]).round(3)
    # CK+OO'ya QMOOD eklemek fark yaratıyor mu? (eşli Wilcoxon, aynı katlar)
    testler = []
    for mad in modeller:
        s = sonuc[sonuc["model"] == mad].pivot(index="kat", columns="kume", values="AUC")
        for kume in kumeler:
            if kume == "CK+OO metrikleri (17)":
                continue
            _, p = wilcoxon(s[kume], s["CK+OO metrikleri (17)"])
            testler.append({"model": mad, "kume": kume, "AUC_farki_CK_ya_gore":
                            round((s[kume] - s["CK+OO metrikleri (17)"]).mean(), 3),
                            "wilcoxon_p": round(p, 4)})
    testler = pd.DataFrame(testler)
    ozet.to_csv(TABLO / "t21_ozellik_kumesi_tahmin.csv")
    testler.to_csv(TABLO / "t22_ozellik_kumesi_wilcoxon.csv", index=False)
    print("\n=== Özellik kümelerinin tahmin başarısı (Lucene, 5x5 CV, SMOTE) ===")
    print(ozet.to_string())
    print("\n=== CK+OO (17) kümesine göre AUC farkı (eşli Wilcoxon) ===")
    print(testler.to_string(index=False))

    # ---------------------------------------------------- GRAFİKLER
    # s10: Nitelik <-> hata korelasyonu: ham vs LOC sabit (iki seri, nokta grafiği)
    g = iliski[iliski["tur"] == "nitelik"].set_index("degisken").iloc[::-1]
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (ad, s) in enumerate(g.iterrows()):
        ax.plot([s["rho_hata"], s["kismi_rho_LOC_sabit"]], [i, i], color=EKSEN, linewidth=2, zorder=1)
    ax.scatter(g["rho_hata"], range(len(g)), color=MAVI, s=36, zorder=3, edgecolor="white",
               label="Ham korelasyon")
    ax.scatter(g["kismi_rho_LOC_sabit"], range(len(g)), color=TURUNCU, marker="s", s=36, zorder=3,
               edgecolor="white", label="Sınıf büyüklüğü (LOC) sabit")
    ax.axvline(0, color=SOLUK, linewidth=1)
    ax.set_yticks(range(len(g)))
    # * : LOC sabit tutulduğunda da anlamlı (BH düzeltmeli q < 0.05)
    ax.set_yticklabels([ad + ("  *" if s["q_kismi_BH"] < 0.05 else "") for ad, s in g.iterrows()])
    ax.set_xticks([-0.2, -0.1, 0.0, 0.1])
    ax.set_xlabel("Hata sayısı ile Spearman ρ\n(* = LOC sabitken de anlamlı, q < 0.05)")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.2), ncol=1)
    stil.kaydet(fig, SEKIL, "s10_qmood_hata_korelasyon")

    # s11: Özellik kümelerine göre AUC, iki model (RF ve LR), ortalama ± std
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    sira = list(kumeler)[::-1]
    for kayma, (mad, renk, isaret) in zip([0.15, -0.15], [("Rastgele Orman", MAVI, "o"),
                                                          ("Lojistik Regresyon", TURUNCU, "s")]):
        r = sonuc[sonuc["model"] == mad].groupby("kume")["AUC"].agg(["mean", "std"]).loc[sira]
        yk = np.arange(len(r)) + kayma
        ax.errorbar(r["mean"], yk, xerr=r["std"], fmt=isaret, color=renk, ecolor=EKSEN,
                    elinewidth=1.5, capsize=0, markersize=5, markeredgecolor="white", label=mad)
        for yy, v, sd in zip(yk, r["mean"], r["std"]):
            ax.text(v + sd + 0.005, yy, f"{v:.3f}", va="center", fontsize=6.5, color=MUREKKEP)
    ax.axvline(0.5, color=SOLUK, linestyle=(0, (3, 3)), linewidth=1)
    ax.set_yticks(range(len(sira)))
    ax.set_yticklabels(sira)
    ax.set_xlabel("ROC-AUC (Lucene, 5×5 CV, ort. ± std)")
    ax.set_xlim(0.48, 0.86)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.4, 1.17), ncol=2)
    stil.kaydet(fig, SEKIL, "s11_ozellik_kumesi_auc")
    print(f"\nGrafikler kaydedildi: {SEKIL}")


if __name__ == "__main__":
    main()
