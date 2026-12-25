"""Tüm grafiklerde ortak kullanılan renkler ve matplotlib ayarları."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Kategorik sıra (renk körlüğüne göre doğrulanmış sabit sıra) ve nötr tonlar
MAVI, TURUNCU, CAMGOBEGI, SARI = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
KIRMIZI = "#e34948"
MUREKKEP, IKINCIL, SOLUK = "#0b0b0b", "#52514e", "#898781"
IZGARA, EKSEN = "#e1e0d9", "#c3c2b7"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 9,
    "axes.edgecolor": EKSEN, "axes.labelcolor": IKINCIL, "xtick.color": IKINCIL,
    "ytick.color": IKINCIL, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": IZGARA, "grid.linewidth": 0.6,
    "axes.axisbelow": True, "savefig.dpi": 300, "savefig.bbox": "tight",
})


def kaydet(fig, klasor, ad):
    """Şekli rapor için PDF, sunum için PNG olarak kaydeder."""
    klasor.mkdir(parents=True, exist_ok=True)
    fig.savefig(klasor / f"{ad}.pdf")
    fig.savefig(klasor / f"{ad}.png")
    plt.close(fig)
