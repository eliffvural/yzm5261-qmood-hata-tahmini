"""
ADIM 3 - QMOOD kalite niteliklerinin hesaplanması ve sürümler boyunca incelenmesi (RQ1).

Ne yapar?
  1) 02_ adımında çıkarılan 11 tasarım metriğini okur.
  2) Bansiya & Davis (2002) yöntemine göre her metriği İLK sürüme (1.9.1) bölerek
     normalize eder (ilk sürümde hepsi 1.0 olur).
  3) 6 kalite niteliğini ağırlıklı formüllerle hesaplar; ayrıca 6 niteliğin
     toplamı olan Toplam Kalite İndeksini (TQI) verir.
  4) Ardışık sürüm geçişlerindeki yüzde değişimi hesaplar, ana / ara
     (hata düzeltme) geçişlerini karşılaştırır.
  5) Katkı analizi: Son sürümdeki değişimin hangi tasarım özelliğinden
     kaynaklandığını ayrıştırır.
  6) Eğilim testi: Her nitelik için sürüm sırası ile Spearman korelasyonu.
  7) Grafikleri results/figures/ altına PDF (rapor için) ve PNG (sunum için) yazar.

Çalıştırma:
  .venv/bin/python proje1-hibrit/src/03_kalite_nitelikleri.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

KOK = Path(__file__).resolve().parents[1]
TABLO = KOK / "results" / "tables"
SEKIL = KOK / "results" / "figures"

# Tasarım özelliği -> onu ölçen QMOOD metriği (Bansiya & Davis 2002, Tablo 4)
OZELLIK_METRIK = {
    "Tasarım Boyutu": "DSC", "Hiyerarşiler": "NOH", "Soyutlama": "ANA",
    "Kapsülleme": "DAM", "Bağlaşım": "DCC", "Uyum": "CAM", "Kompozisyon": "MOA",
    "Kalıtım": "MFA", "Çok Biçimlilik": "NOP", "Mesajlaşma": "CIS", "Karmaşıklık": "NOM",
}

# Kalite niteliği formülleri (Bansiya & Davis 2002, Tablo 5) - ağırlıklar metrik cinsinden
FORMULLER = {
    "Tekrar Kullanılabilirlik": {"DCC": -0.25, "CAM": 0.25, "CIS": 0.5, "DSC": 0.5},
    "Esneklik": {"DAM": 0.25, "DCC": -0.25, "MOA": 0.5, "NOP": 0.5},
    "Anlaşılırlık": {"ANA": -0.33, "DAM": 0.33, "DCC": -0.33, "CAM": 0.33,
                     "NOP": -0.33, "NOM": -0.33, "DSC": -0.33},
    "İşlevsellik": {"CAM": 0.12, "NOP": 0.22, "CIS": 0.22, "DSC": 0.22, "NOH": 0.22},
    "Genişletilebilirlik": {"ANA": 0.5, "DCC": -0.5, "MFA": 0.5, "NOP": 0.5},
    "Etkinlik": {"ANA": 0.2, "DAM": 0.2, "MOA": 0.2, "MFA": 0.2, "NOP": 0.2},
}
METRIK_OZELLIK = {m: o for o, m in OZELLIK_METRIK.items()}

# --- Grafik stili: baskıda ve renk körlüğünde ayırt edilebilir -------------------
MAVI, KIRMIZI = "#2a78d6", "#e34948"            # sabit kategorik / ıraksak kutuplar
MUREKKEP, IKINCIL, SOLUK = "#0b0b0b", "#52514e", "#898781"
IZGARA, EKSEN = "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.edgecolor": EKSEN, "axes.labelcolor": IKINCIL, "xtick.color": IKINCIL,
    "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def kaydet(fig, ad):
    fig.savefig(SEKIL / f"{ad}.pdf")
    fig.savefig(SEKIL / f"{ad}.png")
    plt.close(fig)


def main() -> None:
    SEKIL.mkdir(parents=True, exist_ok=True)
    ham = pd.read_csv(TABLO / "t3_qmood_tasarim_metrikleri.csv", dtype={"surum": str}).set_index("surum")
    tur = ham["tur"]
    metrikler = ham[list(OZELLIK_METRIK.values())]

    # 1) Normalizasyon: her metrik ilk sürümdeki değerine bölünür
    norm = metrikler / metrikler.iloc[0]
    norm.round(4).to_csv(TABLO / "t5_normalize_tasarim_ozellikleri.csv")

    # 2) Kalite nitelikleri + TQI
    nit = pd.DataFrame({ad: sum(w * norm[m] for m, w in f.items()) for ad, f in FORMULLER.items()})
    nit["TQI"] = nit.sum(axis=1)
    nit.insert(0, "tur", tur)
    nit.round(3).to_csv(TABLO / "t6_kalite_nitelikleri.csv")
    print("=== KALİTE NİTELİKLERİ (ilk sürüm = referans) ===")
    print(nit.round(3).to_string())

    # 2b) Boyuttan arındırılmış nitelikler: DSC ve NOH toplam (mutlak) değerler olduğu
    #     için projenin büyümesiyle doğrudan artar. Bunları referansta (1.0) sabitleyip
    #     yalnızca ortalama tabanlı (sınıf başına) özelliklerin etkisine bakarız.
    norm_bn = norm.copy()
    norm_bn[["DSC", "NOH"]] = 1.0
    nit_bn = pd.DataFrame({ad: sum(w * norm_bn[m] for m, w in f.items()) for ad, f in FORMULLER.items()})
    nit_bn["TQI"] = nit_bn.sum(axis=1)
    nit_bn.round(3).to_csv(TABLO / "t6b_kalite_nitelikleri_boyuttan_arindirilmis.csv")
    print("\n=== BOYUTTAN ARINDIRILMIŞ KALİTE NİTELİKLERİ (DSC, NOH sabit) ===")
    print(nit_bn.round(3).to_string())

    # 3) Ardışık geçişlerdeki değişim (mutlak fark; Anlaşılırlık negatif ölçekte
    #    olduğundan yüzde yerine referans birimi cinsinden fark kullanılır)
    niteller = list(FORMULLER) + ["TQI"]
    gecis = []
    for a, b in zip(nit.index[:-1], nit.index[1:]):
        satir = {"gecis": f"{a}→{b}", "tur": "ara" if tur[b] == "ara" else "ana"}
        satir.update({n: nit.loc[b, n] - nit.loc[a, n] for n in niteller})
        gecis.append(satir)
    gecis = pd.DataFrame(gecis).set_index("gecis")
    gecis.round(4).to_csv(TABLO / "t7_surum_gecis_degisimleri.csv")
    ozet_gecis = gecis.groupby("tur")[niteller].apply(lambda d: d.abs().mean()).round(4)
    print("\n=== Geçiş türüne göre ortalama |değişim| ===")
    print(ozet_gecis.to_string())

    # 4) Katkı analizi: son sürümde her niteliğin 1.9.1'e göre değişimi = Σ w·(norm-1)
    son = nit.index[-1]
    katki = pd.DataFrame({ad: {METRIK_OZELLIK[m]: w * (norm.loc[son, m] - 1) for m, w in f.items()}
                          for ad, f in FORMULLER.items()}).fillna(0.0)
    katki.round(3).to_csv(TABLO / "t8_katki_analizi_son_surum.csv")
    print(f"\n=== Katkı analizi ({nit.index[0]} → {son}) ===")
    print(katki.round(3).to_string())

    # 5) Eğilim testi (yalnızca ana sürümler, n=8; ara sürümler tekrar sayılmasın)
    ana = nit[nit["tur"] == "ana"]
    egilim = pd.DataFrame({n: spearmanr(np.arange(len(ana)), ana[n]) for n in niteller},
                          index=["spearman_rho", "p_degeri"]).T
    bn_ana = nit_bn.loc[ana.index, "TQI"]
    egilim.loc["TQI (boyuttan arındırılmış)"] = spearmanr(np.arange(len(bn_ana)), bn_ana)
    egilim = egilim.astype(float).round(3)
    egilim.to_csv(TABLO / "t9_egilim_testi.csv")
    print("\n=== Eğilim testi (ana sürümler, Spearman) ===")
    print(egilim.to_string())

    # ------------------------------------------------------------------ GRAFİKLER
    x = np.arange(len(nit))
    ara_mi = (nit["tur"] == "ara").to_numpy()

    # Şekil A: 6 niteliğin küçük çoklu grafiği (her panel tek seri).
    # Tüm paneller AYNI genişlikte y-aralığı kullanır; böylece küçük değişimler
    # (ör. Esneklik ±0.04) büyük dalgalanma gibi görünmez.
    pozitif = [n for n in FORMULLER if n != "Anlaşılırlık"]
    alt, ust = nit[pozitif].min().min(), nit[pozitif].max().max()
    pay = 0.06 * (ust - alt)
    aralik = (ust - alt) + 2 * pay
    fig, eksenler = plt.subplots(2, 3, figsize=(7.2, 4.0), sharex=True)
    for ax, n in zip(eksenler.flat, FORMULLER):
        if n == "Anlaşılırlık":
            merkez = (nit[n].min() + nit[n].max()) / 2
            ax.set_ylim(merkez - aralik / 2, merkez + aralik / 2)
        else:
            ax.set_ylim(alt - pay, ust + pay)
        y = nit[n].to_numpy()
        ax.plot(x, y, color=MAVI, linewidth=2, zorder=2)
        ax.scatter(x[~ara_mi], y[~ara_mi], s=22, color=MAVI, zorder=3,
                   edgecolor="white", linewidth=1)
        ax.scatter(x[ara_mi], y[ara_mi], s=22, facecolor="white", edgecolor=MAVI,
                   linewidth=1.5, zorder=3)
        ref = y[0]
        ax.axhline(ref, color=SOLUK, linewidth=0.8, linestyle=(0, (3, 3)), zorder=1)
        ax.set_title(n, color=MUREKKEP, loc="left", fontweight="bold")
        ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=7, color=MUREKKEP)
        ax.set_xlim(-0.5, len(x) - 0.2)
    for ax in eksenler[-1]:
        ax.set_xticks(x)
        ax.set_xticklabels(nit.index, rotation=60, fontsize=7)
    fig.text(0.0, 0.5, "Kalite niteliği değeri (1.9.1 = referans)", rotation=90,
             va="center", color=IKINCIL)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], marker="o", color=MAVI, markersize=5, label="Ana sürüm"),
                        Line2D([], [], marker="o", color=MAVI, markerfacecolor="white",
                               markersize=5, label="Ara (hata düzeltme) sürümü"),
                        Line2D([], [], color=SOLUK, linestyle=(0, (3, 3)), label="1.9.1 referans düzeyi")],
               loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout(rect=(0.02, 0, 1, 0.97))
    kaydet(fig, "s1_kalite_nitelikleri_surumler")

    # Şekil B: TQI - standart ve boyuttan arındırılmış (iki seri, lejant + doğrudan etiket)
    TURUNCU = "#eb6834"
    fig, ax = plt.subplots(figsize=(3.6, 2.4))
    for seri, renk, etiket, isaret in [(nit["TQI"], MAVI, "Standart QMOOD", "o"),
                                       (nit_bn["TQI"], TURUNCU, "Boyuttan arındırılmış", "s")]:
        y = seri.to_numpy()
        ax.plot(x, y, color=renk, linewidth=2, label=etiket)
        ax.scatter(x[~ara_mi], y[~ara_mi], s=24, color=renk, marker=isaret, edgecolor="white", zorder=3)
        ax.scatter(x[ara_mi], y[ara_mi], s=24, facecolor="white", edgecolor=renk, marker=isaret,
                   linewidth=1.5, zorder=3)
        ax.annotate(f"{y[-1]:.2f}", (x[-1], y[-1]), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7, color=MUREKKEP)
    ax.axhline(nit["TQI"].iloc[0], color=SOLUK, linewidth=0.8, linestyle=(0, (3, 3)))
    ax.set_xticks(x)
    ax.set_xticklabels(nit.index, rotation=60, fontsize=7)
    ax.set_ylabel("TQI (6 niteliğin toplamı)")
    ax.set_xlim(-0.5, len(x) - 0.1)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    kaydet(fig, "s2_toplam_kalite_indeksi")

    # Şekil C: normalize tasarım özellikleri ısı haritası (ıraksak: 1.0 = değişim yok)
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    cmap = LinearSegmentedColormap.from_list("irs", [KIRMIZI, "#f0efec", MAVI])
    veri = np.log2(norm.T.to_numpy())                 # oran -> log2: simetrik ölçek
    lim = np.abs(veri).max()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    im = ax.imshow(veri, cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), aspect="auto")
    ax.set_xticks(range(len(norm.index)))
    ax.set_xticklabels(norm.index, rotation=60, fontsize=7)
    ax.set_yticks(range(len(norm.columns)))
    ax.set_yticklabels([f"{METRIK_OZELLIK[m]} ({m})" for m in norm.columns], fontsize=7)
    ax.grid(False)
    for i in range(veri.shape[0]):
        for j in range(veri.shape[1]):
            if j == veri.shape[1] - 1:
                ax.text(j, i, f"{norm.T.iloc[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if abs(veri[i, j]) > lim * 0.6 else MUREKKEP)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("log₂(değer / 1.9.1 değeri)\nmavi = arttı, kırmızı = azaldı\n(iyi/kötü anlamı taşımaz)",
                 color=IKINCIL, fontsize=7)
    cb.outline.set_visible(False)
    kaydet(fig, "s3_tasarim_ozellikleri_isi_haritasi")

    # Şekil D: katkı analizi (pozitif katkı mavi, negatif kırmızı)
    fig, eksenler = plt.subplots(2, 3, figsize=(7.2, 4.6))
    for ax, n in zip(eksenler.flat, FORMULLER):
        k = katki[n][katki[n] != 0].sort_values()
        renk = [MAVI if v >= 0 else KIRMIZI for v in k]
        ax.barh(k.index, k.values, color=renk, height=0.6)
        ax.axvline(0, color=EKSEN, linewidth=0.8)
        boyutsuz = k.drop(["Tasarım Boyutu", "Hiyerarşiler"], errors="ignore").sum()
        ax.set_title(n, loc="left", color=MUREKKEP, fontsize=8, fontweight="bold", pad=26)
        ax.text(0, 1.02, f"Δ toplam = {k.sum():+.2f}\nboyut hariç = {boyutsuz:+.2f}",
                transform=ax.transAxes, fontsize=7, color=IKINCIL, va="bottom", ha="left")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", visible=False)
    fig.supxlabel(f"Niteliğe katkı: ağırlık × (normalize değer − 1), {nit.index[0]} → {son}",
                  color=IKINCIL, fontsize=8)
    fig.tight_layout(h_pad=1.5, w_pad=1.0)
    kaydet(fig, "s4_katki_analizi")

    print(f"\nGrafikler kaydedildi: {SEKIL}")


if __name__ == "__main__":
    main()
