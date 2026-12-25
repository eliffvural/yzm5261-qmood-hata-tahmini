"""
ADIM 4b - Modellerin istatistiksel karşılaştırması ve SHAP ile açıklanabilirlik (RQ2).

Ne yapar?
  1) Friedman testi: 7 modelin (SMOTE'lu) MCC ve AUC değerleri arasında anlamlı fark var mı?
     Bloklar = 5 sistem x 25 kat = 125 eşli ölçüm.
  2) Nemenyi post-hoc testi + ortalama sıralar: Hangi modeller birbirinden farklı?
  3) Cliff's delta: En iyi model ile diğerleri arasındaki farkın BÜYÜKLÜĞÜ
     (|d| < 0.147 önemsiz, < 0.33 küçük, < 0.474 orta, üstü büyük).
  4) SHAP: En iyi model 5 sistemin birleşik verisiyle eğitilir; her metriğin
     tahmine katkısı hesaplanır. Sağlamlık kontrolü için CatBoost ile de tekrarlanır.
  5) Grafikler: s5 (model karşılaştırması), s6 (ortalama sıralar), s7 (CPDP vs WPDP),
     s8 (SHAP önem sırası), s9 (SHAP dağılım grafiği).

Çalıştırma (önce 04_hata_tahmini.py çalıştırılmış olmalı; ~1-2 dk):
  .venv/bin/python proje1-hibrit/src/04b_istatistik_shap.py
"""
from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
import scikit_posthocs as sp
import shap
from scipy.stats import friedmanchisquare, spearmanr, studentized_range

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stil  # noqa: E402
from stil import plt, MAVI, TURUNCU, MUREKKEP, IKINCIL, SOLUK, EKSEN  # noqa: E402

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[1]
TABLO = KOK / "results" / "tables"
SEKIL = KOK / "results" / "figures"

# 04_ betiğindeki tanımları yeniden kullan
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("ht", Path(__file__).parent / "04_hata_tahmini.py")
ht = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ht)

MODEL_SIRASI = ["Lojistik Regresyon", "Karar Ağacı", "KNN", "Rastgele Orman",
                "XGBoost", "LightGBM", "CatBoost"]


def cliffs_delta(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    buyuk = (a[:, None] > b[None, :]).sum()
    kucuk = (a[:, None] < b[None, :]).sum()
    return (buyuk - kucuk) / (len(a) * len(b))


def buyukluk(d: float) -> str:
    d = abs(d)
    return "önemsiz" if d < 0.147 else "küçük" if d < 0.33 else "orta" if d < 0.474 else "büyük"


def main() -> None:
    kat = pd.read_csv(KOK / "data" / "processed" / "ml_wpdp_kat_sonuclari.csv")
    sm = kat[kat["smote"] & kat["model"].isin(MODEL_SIRASI)]

    # ------------------------------------------------ 1-3) İstatistiksel testler
    satirlar, siralar = [], {}
    for olcut in ["MCC", "AUC"]:
        genis = sm.pivot_table(index=["sistem", "kat"], columns="model", values=olcut)[MODEL_SIRASI]
        stat, p = friedmanchisquare(*[genis[m] for m in MODEL_SIRASI])
        ort_sira = genis.rank(axis=1, ascending=False).mean().sort_values()
        siralar[olcut] = ort_sira
        k, n = len(MODEL_SIRASI), len(genis)
        cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
        nemenyi = sp.posthoc_nemenyi_friedman(genis.to_numpy())
        nemenyi.index = nemenyi.columns = MODEL_SIRASI
        nemenyi.round(4).to_csv(TABLO / f"t15_nemenyi_{olcut.lower()}.csv")
        en_iyi = ort_sira.index[0]
        print(f"\n=== {olcut}: Friedman χ²={stat:.1f}, p={p:.2e}, N={n} blok, "
              f"Nemenyi kritik fark (CD)={cd:.3f} ===")
        for m in ort_sira.index:
            d = cliffs_delta(genis[en_iyi], genis[m]) if m != en_iyi else np.nan
            satirlar.append({"olcut": olcut, "model": m, "ortalama_sira": round(ort_sira[m], 2),
                             "ortalama_deger": round(genis[m].mean(), 3),
                             f"nemenyi_p_vs_en_iyi": round(nemenyi.loc[en_iyi, m], 4) if m != en_iyi else np.nan,
                             "cliffs_delta_vs_en_iyi": round(d, 3) if m != en_iyi else np.nan,
                             "etki_buyuklugu": buyukluk(d) if m != en_iyi else "—",
                             "friedman_p": p, "CD": round(cd, 3)})
            print(f"  {m:<20} sıra={ort_sira[m]:.2f}  ort={genis[m].mean():.3f}"
                  + ("" if m == en_iyi else
                     f"  Nemenyi p={nemenyi.loc[en_iyi, m]:.4f}  Cliff d={d:+.3f} ({buyukluk(d)})"))
    pd.DataFrame(satirlar).to_csv(TABLO / "t14_istatistiksel_karsilastirma.csv", index=False)

    # ------------------------------------------------ 4) SHAP
    df = pd.read_csv(KOK / "data" / "processed" / "bpd_tum_sistemler.csv")
    X, y = df[ht.METRIKLER].to_numpy(float), df["buggy"].to_numpy()
    onem, shap_tum = {}, {}
    for ad in ["Rastgele Orman", "CatBoost"]:
        bh = ht.boru_hatti(ad, smote=True).fit(X, y)
        # Modelin gördüğü özellik uzayı: log1p + standartlaştırma (SMOTE yalnızca eğitimde)
        Xt = bh.named_steps["olcek"].transform(bh.named_steps["log"].transform(X))
        rng = np.random.RandomState(ht.TOHUM)
        idx = rng.choice(len(Xt), size=1500, replace=False)       # hesaplama süresi için örneklem
        aciklayici = shap.TreeExplainer(bh.named_steps["model"])
        deger = aciklayici.shap_values(Xt[idx])
        if isinstance(deger, list):                 # eski shap sürümleri: [sınıf0, sınıf1]
            deger = deger[1]
        elif deger.ndim == 3:                       # (n, özellik, sınıf)
            deger = deger[:, :, 1]
        onem[ad] = pd.Series(np.abs(deger).mean(axis=0), index=ht.METRIKLER)
        shap_tum[ad] = deger
        if ad == "Rastgele Orman":
            shap_rf, on_isleme_X, sistem_idx = deger, Xt[idx], df["system"].to_numpy()[idx]

    onem_df = pd.DataFrame(onem).sort_values("Rastgele Orman", ascending=False)
    onem_df["sira_RF"] = onem_df["Rastgele Orman"].rank(ascending=False).astype(int)
    onem_df["sira_CatBoost"] = onem_df["CatBoost"].rank(ascending=False).astype(int)
    rho, p = spearmanr(onem_df["Rastgele Orman"], onem_df["CatBoost"])
    onem_df.round(4).to_csv(TABLO / "t16_shap_onem.csv")
    print(f"\n=== SHAP metrik önemi (ortalama |SHAP|) — RF ile CatBoost sıralama uyumu: "
          f"Spearman ρ={rho:.2f} (p={p:.1e}) ===")
    print(onem_df.round(4).to_string())

    # Metrikler arası güçlü ilişkiler (çoklu doğrusallık kontrolü)
    kor = df[ht.METRIKLER].corr(method="spearman")
    ciftler = [(a, b, kor.loc[a, b]) for i, a in enumerate(ht.METRIKLER)
               for b in ht.METRIKLER[i + 1:] if abs(kor.loc[a, b]) >= 0.8]
    ciftler = pd.DataFrame(ciftler, columns=["metrik_1", "metrik_2", "spearman_rho"]) \
        .sort_values("spearman_rho", ascending=False).round(3)
    ciftler.to_csv(TABLO / "t19_guclu_iliskili_metrikler.csv", index=False)
    print(f"\n=== |ρ| ≥ 0.8 olan metrik çiftleri: {len(ciftler)} adet ===")
    print(ciftler.to_string(index=False))

    # Metrik ailesi düzeyinde SHAP: ilişkili metriklerin katkısı aile içinde toplanır,
    # böylece modelin önemi ilişkili metrikler arasında nasıl paylaştırdığından etkilenmez.
    AILELER = {
        "Boyut / Karmaşıklık": ["numberOfLinesOfCode", "numberOfMethods", "wmc", "numberOfAttributes",
                                "numberOfPublicMethods", "numberOfPrivateMethods",
                                "numberOfPrivateAttributes", "numberOfPublicAttributes"],
        "Bağlaşım": ["cbo", "fanIn", "fanOut", "rfc"],
        "Uyum": ["lcom"],
        "Kalıtım": ["dit", "noc", "numberOfMethodsInherited", "numberOfAttributesInherited"],
    }
    aile = {}
    for ad, deger in shap_tum.items():
        d = pd.DataFrame(deger, columns=ht.METRIKLER)
        pay = pd.Series({a: d[m].sum(axis=1).abs().mean() for a, m in AILELER.items()})
        aile[ad] = (100 * pay / pay.sum()).round(1)
    aile = pd.DataFrame(aile)
    aile.to_csv(TABLO / "t18_shap_aile_payi.csv")
    print("\n=== Metrik ailesi düzeyinde SHAP payı (%) ===")
    print(aile.to_string())

    # Sistem bazında ilk 5 metrik (aynı model, sistemlere göre gruplanmış SHAP)
    sist = pd.DataFrame({s: pd.Series(np.abs(shap_rf[sistem_idx == s]).mean(axis=0), index=ht.METRIKLER)
                         for s in ht.SISTEMLER})
    ilk5 = {ht.SISTEMLER[s]: list(sist[s].sort_values(ascending=False).index[:5]) for s in sist}
    pd.DataFrame(ilk5).to_csv(TABLO / "t17_shap_sistem_bazinda_ilk5.csv", index_label="sira")
    print("\n=== Sistem bazında en etkili 5 metrik ===")
    print(pd.DataFrame(ilk5).to_string())

    # ------------------------------------------------ 5) GRAFİKLER
    genel = pd.read_csv(TABLO / "t11_wpdp_genel_ozet.csv")

    # s5: Model karşılaştırması - MCC, SMOTE'lu vs SMOTE'suz (nokta grafiği, 2 seri)
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    sira = (genel[genel["smote"] & genel["model"].isin(MODEL_SIRASI)]
            .sort_values("MCC")["model"].tolist())
    taban = genel[genel["model"].str.startswith("Çoğunluk")].iloc[0]
    for ax, olcut in zip(eksenler, ["MCC", "Accuracy"]):
        for smote, renk, etiket, isaret in [(False, TURUNCU, "SMOTE'suz", "s"), (True, MAVI, "SMOTE'lu", "o")]:
            g = genel[genel["smote"] == smote].set_index("model").loc[sira]
            ax.scatter(g[olcut], range(len(sira)), color=renk, marker=isaret, s=36,
                       edgecolor="white", linewidth=1, zorder=3, label=etiket)
        ax.axvline(taban[olcut], color=SOLUK, linestyle=(0, (3, 3)), linewidth=1)
        ax.text(taban[olcut], -0.85, f" çoğunluk tabanı = {taban[olcut]:.2f}",
                fontsize=6.5, color=IKINCIL, va="center")
        ax.set_yticks(range(len(sira)))
        ax.set_yticklabels(sira)
        ax.set_ylim(-1.2, len(sira) - 0.5)
        ax.set_title(olcut + (" (yüksek = iyi)" if olcut == "MCC" else " (yanıltıcı!)"),
                     loc="left", color=MUREKKEP, fontweight="bold")
        ax.grid(axis="y", visible=False)
    eksenler[1].set_xlim(right=max(0.85, genel["Accuracy"].max() + 0.01))
    h, e = eksenler[0].get_legend_handles_labels()
    fig.legend(h, e, frameon=False, loc="upper center", ncol=2, fontsize=7, bbox_to_anchor=(0.55, 1.06))
    fig.tight_layout()
    stil.kaydet(fig, SEKIL, "s5_model_karsilastirma_mcc_accuracy")

    # s6: Ortalama sıra grafiği + Nemenyi kritik fark çubuğu (MCC)
    r = siralar["MCC"]
    cd = pd.DataFrame(satirlar).query("olcut=='MCC'")["CD"].iloc[0]
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    ax.scatter(r.values, range(len(r)), color=MAVI, s=36, zorder=3, edgecolor="white")
    for i, (m, v) in enumerate(r.items()):
        ax.text(v + 0.08, i, f"{v:.2f}", va="center", fontsize=7, color=MUREKKEP)
    ax.set_yticks(range(len(r)))
    ax.set_yticklabels(r.index)
    ax.invert_yaxis()
    ax.set_xlabel("Ortalama sıra (MCC, 1 = en iyi)")
    ax.plot([r.iloc[0], r.iloc[0] + cd], [-0.7, -0.7], color=MUREKKEP, linewidth=2)
    ax.text(r.iloc[0] + cd / 2, -0.95, f"CD = {cd:.2f}", ha="center", fontsize=7, color=MUREKKEP)
    ax.set_ylim(len(r) - 0.5, -1.3)
    ax.grid(axis="y", visible=False)
    stil.kaydet(fig, SEKIL, "s6_ortalama_sira_nemenyi")

    # s7: CPDP vs WPDP AUC (her model için iki nokta + bağlantı çizgisi)
    kars = pd.read_csv(TABLO / "t13_cpdp_wpdp_karsilastirma.csv").groupby("model")[["AUC_wpdp", "AUC_cpdp"]].mean()
    kars = kars.sort_values("AUC_wpdp")
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    for i, (m, s) in enumerate(kars.iterrows()):
        ax.plot([s["AUC_cpdp"], s["AUC_wpdp"]], [i, i], color=EKSEN, linewidth=2, zorder=1)
    ax.scatter(kars["AUC_wpdp"], range(len(kars)), color=MAVI, s=36, zorder=3,
               edgecolor="white", label="Proje içi (WPDP)")
    ax.scatter(kars["AUC_cpdp"], range(len(kars)), color=TURUNCU, marker="s", s=36, zorder=3,
               edgecolor="white", label="Projeler arası (CPDP)")
    ax.axvline(0.5, color=SOLUK, linestyle=(0, (3, 3)), linewidth=1)
    ax.text(0.505, -0.6, "rastgele tahmin", fontsize=6.5, color=IKINCIL)
    ax.set_yticks(range(len(kars)))
    ax.set_yticklabels(kars.index)
    ax.set_xlabel("ROC-AUC (5 sistemin ortalaması)")
    ax.set_ylim(-0.9, len(kars) - 0.4)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    stil.kaydet(fig, SEKIL, "s7_cpdp_wpdp_auc")

    # s8: SHAP önem sırası (RF) - tek seri yatay çubuk
    o = onem_df["Rastgele Orman"].sort_values()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ax.barh(o.index, o.values, color=MAVI, height=0.6)
    for i, v in enumerate(o.values):
        ax.text(v, i, f" {v:.3f}", va="center", fontsize=6.5, color=MUREKKEP)
    ax.set_xlabel("Ortalama |SHAP değeri| (tahmine etkisi)")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, o.max() * 1.18)
    stil.kaydet(fig, SEKIL, "s8_shap_onem_sirasi")

    # s9: SHAP dağılım (beeswarm) grafiği - ilk 10 metrik
    plt.figure()
    shap.summary_plot(shap_rf, on_isleme_X, feature_names=ht.METRIKLER, max_display=10,
                      show=False, plot_size=(5.0, 3.6))
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP değeri (sağ = hatalı tahminini artırır)", fontsize=8, color=IKINCIL)
    fig.axes[0].tick_params(axis="y", labelsize=8)
    fig.axes[0].tick_params(axis="x", labelsize=7)
    if len(fig.axes) > 1:
        fig.axes[1].set_ylabel("Metrik değeri", fontsize=7, color=IKINCIL)
        fig.axes[1].set_yticklabels(["Düşük", "Yüksek"], fontsize=7)
    stil.kaydet(fig, SEKIL, "s9_shap_dagilim")
    print(f"\nGrafikler kaydedildi: {SEKIL}")


if __name__ == "__main__":
    main()
