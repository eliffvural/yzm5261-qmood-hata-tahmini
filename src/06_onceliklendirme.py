"""
ADIM 6 - Pratik karşılık: test ve gözden geçirme önceliklendirmesi.

Soru: Sınırlı zamanı olan bir ekip, Lucene 2.4'teki sınıfları hangi sıraya göre incelerse
      hataların en büyük kısmını en az emekle bulur?

Karşılaştırılan sıralamalar (riskliden güvenliye):
  * Rastgele (beklenen değer, köşegen)
  * LOC: büyük sınıftan küçüğe
  * QMOOD Anlaşılırlık: düşükten yükseğe (eğitim ve hata geçmişi gerektirmez)
  * QMOOD TQI: düşükten yükseğe
  * Model: Lojistik Regresyon, 17 CK+OO metriği, SMOTE, 5x5 çapraz doğrulamadan
    sınıf başına ortalama test olasılığı (sınıf, kendi olasılığını hesaplayan modelin
    eğitiminde hiç yer almaz)
  * En iyi olası sıralama (üst sınır; hatalar önceden bilinseydi)

İki emek tanımı:
  1) İncelenen sınıf oranı: "sınıfların ilk %20'sine bakınca hataların yüzde kaçı bulunur?"
  2) İncelenen kod oranı (LOC): emek kod satırıyla orantılıdır. Büyük sınıfları öne alan
     sıralamalar burada cezalandırılır; literatürde emek duyarlı değerlendirme budur.
     Popt: eğrinin altındaki alanın en iyi ve en kötü sıralamaya göre normalize hâli (0-1).

Belirsizlik: sınıflar yeniden örneklenerek (bootstrap, 2000 tekrar) %95 güven aralığı.

Çalıştırma:
  .venv/bin/python proje1-hibrit/src/06_onceliklendirme.py
"""
from pathlib import Path
import importlib.util
import sys
import warnings

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import FunctionTransformer, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stil  # noqa: E402
from stil import plt, MAVI, TURUNCU, CAMGOBEGI, MUREKKEP, SOLUK  # noqa: E402

warnings.filterwarnings("ignore")
KOK = Path(__file__).resolve().parents[1]
TABLO = KOK / "results" / "tables"
SEKIL = KOK / "results" / "figures"
TOHUM = 42
ESIK = 0.20

_spec = importlib.util.spec_from_file_location("as3", Path(__file__).parent / "05_qmood_hata_iliskisi.py")
as3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(as3)


def model_olasiligi(df: pd.DataFrame) -> np.ndarray:
    """5x5 çapraz doğrulamada her sınıfın test olasılıklarının ortalaması."""
    X = df[as3.ht.METRIKLER]
    y = df["buggy"].to_numpy()
    toplam, sayac = np.zeros(len(df)), np.zeros(len(df))
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=TOHUM)
    for eg, te in cv.split(X, y):
        bh = Pipeline([("log", FunctionTransformer(np.log1p)), ("olcek", StandardScaler()),
                       ("smote", SMOTE(random_state=TOHUM)),
                       ("model", LogisticRegression(max_iter=2000))]).fit(X.iloc[eg], y[eg])
        toplam[te] += bh.predict_proba(X.iloc[te])[:, 1]
        sayac[te] += 1
    return toplam / sayac


def sirala(risk: np.ndarray, rng) -> np.ndarray:
    """Riskliden güvenliye indeksler; eşitlikler rastgele bozulur."""
    return np.lexsort((rng.random(len(risk)), -risk))


def egri(sira, hata, loc, eksen):
    """x: incelenen oran (sınıf ya da LOC), y: bulunan hata oranı. Başta (0,0) var."""
    h = np.concatenate([[0], np.cumsum(hata[sira])]) / hata.sum()
    if eksen == "sinif":
        x = np.arange(len(sira) + 1) / len(sira)
    else:
        x = np.concatenate([[0], np.cumsum(loc[sira])]) / loc.sum()
    return x, h


def esikte(x, h, esik=ESIK):
    return float(np.interp(esik, x, h))


def alan(x, h):
    return float(np.trapezoid(h, x))


def olc(risk_sozluk, hata, loc, rng):
    """Her sıralama için eşikteki hata oranı ve Popt."""
    sonuc = {}
    en_iyi_s = sirala(hata.astype(float), rng)
    en_iyi_l = sirala(hata / loc, rng)
    en_kotu_l = sirala(-(hata / loc), rng)
    a_iyi = alan(*egri(en_iyi_l, hata, loc, "loc"))
    a_kotu = alan(*egri(en_kotu_l, hata, loc, "loc"))
    for ad, risk in risk_sozluk.items():
        s = en_iyi_s if ad == "En iyi olası" else sirala(risk, rng)
        sl = en_iyi_l if ad == "En iyi olası" else s
        xs, hs = egri(s, hata, loc, "sinif")
        xl, hl = egri(sl, hata, loc, "loc")
        sonuc[ad] = {"hata_ilk20_sinif": esikte(xs, hs), "hata_ilk20_loc": esikte(xl, hl),
                     "Popt": (alan(xl, hl) - a_kotu) / (a_iyi - a_kotu)}
    return sonuc


def main() -> None:
    df = as3.veri_hazirla()
    df = pd.concat([df, as3.nitelik_hesapla(df, "sira")], axis=1)
    hata = df["bugs"].to_numpy(float)
    loc = df["numberOfLinesOfCode"].to_numpy(float).clip(min=1)
    rng = np.random.default_rng(TOHUM)

    risk = {
        "Rastgele": rng.random(len(df)),
        "LOC (büyükten küçüğe)": loc,
        "QMOOD Anlaşılırlık": -df["Anlaşılırlık"].to_numpy(),
        "QMOOD TQI": -df["TQI"].to_numpy(),
        "Model (LR, 17 metrik)": model_olasiligi(df),
        "En iyi olası": hata,
    }
    print(f"Lucene 2.4: {len(df)} sınıf, {int((hata > 0).sum())} hatalı, {int(hata.sum())} hata")

    # Rastgele sıralama için beklenen değer: 200 farklı rastgele sıranın ortalaması
    ana = olc(risk, hata, loc, rng)
    rast = [olc({"Rastgele": rng.random(len(df))}, hata, loc, rng)["Rastgele"] for _ in range(200)]
    ana["Rastgele"] = {k: float(np.mean([r[k] for r in rast])) for k in rast[0]}

    # Bootstrap güven aralıkları
    B = 2000
    boot = {ad: {k: [] for k in ana[ad]} for ad in risk if ad != "Rastgele"}
    farklar = {"sinif": [], "loc": []}
    for _ in range(B):
        i = rng.integers(0, len(df), len(df))
        r_b = {ad: v[i] for ad, v in risk.items() if ad != "Rastgele"}
        o = olc(r_b, hata[i], loc[i], rng)
        for ad in boot:
            for k in boot[ad]:
                boot[ad][k].append(o[ad][k])
        farklar["sinif"].append(o["QMOOD Anlaşılırlık"]["hata_ilk20_sinif"] - o["LOC (büyükten küçüğe)"]["hata_ilk20_sinif"])
        farklar["loc"].append(o["QMOOD Anlaşılırlık"]["hata_ilk20_loc"] - o["LOC (büyükten küçüğe)"]["hata_ilk20_loc"])

    satirlar = []
    for ad in risk:
        s = {"siralama": ad}
        for k, v in ana[ad].items():
            s[k] = round(v, 3)
            if ad in boot:
                lo, hi = np.percentile(boot[ad][k], [2.5, 97.5])
                s[f"{k}_ga"] = f"[{lo:.2f}, {hi:.2f}]"
        satirlar.append(s)
    tablo = pd.DataFrame(satirlar)
    tablo.to_csv(TABLO / "t23_onceliklendirme.csv", index=False)
    print("\n=== İlk %20 incelendiğinde bulunan hata oranı ve Popt ===")
    print(tablo.to_string(index=False))

    fark = pd.DataFrame([{
        "karsilastirma": "Anlaşılırlık − LOC", "emek": e,
        "fark": round(float(np.mean(v)), 3),
        "ga_alt": round(float(np.percentile(v, 2.5)), 3),
        "ga_ust": round(float(np.percentile(v, 97.5)), 3),
        "anlamli": bool(np.percentile(v, 2.5) > 0 or np.percentile(v, 97.5) < 0)}
        for e, v in farklar.items()])
    fark.to_csv(TABLO / "t24_onceliklendirme_fark.csv", index=False)
    print("\n=== Anlaşılırlık ile LOC farkı (bootstrap) ===")
    print(fark.to_string(index=False))

    # En riskli 10 sınıf (QMOOD Anlaşılırlık'a göre)
    en = df.assign(sinif=df["fqn"].str.split(".").str[-1]).sort_values("Anlaşılırlık").head(10)
    en = en[["sinif", "fqn", "Anlaşılırlık", "numberOfLinesOfCode", "bugs"]].rename(
        columns={"numberOfLinesOfCode": "LOC", "bugs": "hata"})
    en["LOC_yuzdelik"] = (df["numberOfLinesOfCode"].rank(pct=True).loc[en.index] * 100).round(0)
    en.to_csv(TABLO / "t25_en_riskli_siniflar.csv", index=False)
    print("\n=== Anlaşılırlığı en düşük 10 sınıf ===")
    print(en.to_string(index=False))
    print(f"Genel hatalı oran: {(hata > 0).mean():.3f}; ilk 10'da: {(en['hata'] > 0).mean():.1f}")

    # Şekil: iki emek tanımıyla maliyet-fayda eğrileri
    renk = {"LOC (büyükten küçüğe)": SOLUK, "QMOOD Anlaşılırlık": TURUNCU,
            "Model (LR, 17 metrik)": MAVI, "En iyi olası": CAMGOBEGI}
    fig, eksenler = plt.subplots(1, 2, figsize=(7.2, 3.0))
    for ax, eksen, baslik in zip(eksenler, ["sinif", "loc"],
                                 ["İncelenen sınıf oranı", "İncelenen kod oranı (LOC)"]):
        ax.plot([0, 1], [0, 1], color=SOLUK, lw=0.8, ls=":", label="Rastgele")
        for ad, r in risk.items():
            if ad not in renk:
                continue
            if ad == "En iyi olası":
                s = sirala(hata if eksen == "sinif" else hata / loc, np.random.default_rng(TOHUM))
            else:
                s = sirala(r, np.random.default_rng(TOHUM))
            x, h = egri(s, hata, loc, eksen)
            ax.plot(x, h, color=renk[ad], lw=1.4 if ad != "En iyi olası" else 0.9,
                    ls="--" if ad == "En iyi olası" else "-", label=ad)
        ax.axvline(ESIK, color=MUREKKEP, lw=0.6, alpha=0.4)
        ax.set_xlabel(baslik)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
    eksenler[0].set_ylabel("Bulunan hata oranı")
    eksenler[0].legend(loc="lower right", fontsize=7, frameon=False)
    fig.tight_layout()
    stil.kaydet(fig, SEKIL, "s12_onceliklendirme_egrileri")
    print("\nŞekil kaydedildi: s12_onceliklendirme_egrileri")


if __name__ == "__main__":
    main()
