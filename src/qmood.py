"""
QMOOD tasarım metriği çıkarıcı (Bansiya & Davis, 2002).

Java kaynak kodunu `javalang` ile ayrıştırır (parse), her sınıf için QMOOD'un
tasarım metriklerini hesaplar ve sistem düzeyine toplar.

Metrik tanımları (Bansiya & Davis 2002, Tablo 3'e göre):
  DSC  Design Size in Classes         Sistemdeki toplam tip (sınıf/arayüz/enum) sayısı
  NOH  Number of Hierarchies          En az bir alt tipi olan kök tip sayısı
  ANA  Average Number of Ancestors    Bir tipin sistem içindeki (geçişli) ata sayısı
  DAM  Data Access Metric             (private + protected alan) / toplam alan
  DCC  Direct Class Coupling          Alan ve metot parametreleriyle doğrudan
                                      bağlanılan farklı sistem sınıfı sayısı
  CAM  Cohesion Among Methods         Metot parametre tiplerinin örtüşmesi
                                      Σ|P_m| / (|M| · |P|)
  MOA  Measure of Aggregation         Tipi kullanıcı tanımlı sınıf olan alan sayısı
  MFA  Measure of Functional Abstr.   Kalıtılan metot / (kalıtılan + tanımlanan metot)
  NOP  Number of Polymorphic Methods  Soyut ya da alt sınıfta ezilen (override) metot sayısı
  CIS  Class Interface Size           public metot sayısı
  NOM  Number of Methods              Tanımlanan metot sayısı (yapıcılar hariç)

Sistem düzeyi: DSC ve NOH toplam; diğerleri sınıf ortalamasıdır.
Kapsam kararları:
  * Anonim ve yerel (metot içi) sınıflar dahil edilmez; iç içe adlandırılmış tipler dahildir.
  * DAM, MOA, MFA yalnızca sınıf/enum için hesaplanır (Java <= 7 arayüzleri
    örnek alanı ve gerçekleştirim kalıtımı taşımaz).
  * DAM: alanı olmayan, CAM: parametreli metodu olmayan tipler ortalamaya katılmaz.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import javalang
import numpy as np
import pandas as pd

TIP_DEKLARASYONLARI = (javalang.tree.ClassDeclaration,
                       javalang.tree.InterfaceDeclaration,
                       javalang.tree.EnumDeclaration)


# --------------------------------------------------------------------------- #
# Veri yapıları
# --------------------------------------------------------------------------- #
@dataclass
class Metot:
    ad: str
    imza: tuple                 # (ad, parametre tip adları) -> override tespiti için
    public: bool
    private: bool
    soyut: bool
    statik: bool
    param_tipleri: list         # her parametre için ReferenceType/BasicType düğümü


@dataclass
class Tip:
    fqn: str                    # tam nitelikli ad, ör. org.apache.lucene.index.Term
    tur: str                    # class / interface / enum
    paket: str
    ust_seviye: bool            # top-level mı (iç içe değil)?
    dosya: str
    soyut: bool
    ctx: "Baglam"
    ebeveyn_ref: list = field(default_factory=list)   # extends + implements düğümleri
    alanlar: list = field(default_factory=list)       # (tip düğümü, modifiers, değişken sayısı)
    metotlar: list = field(default_factory=list)
    ebeveynler: list = field(default_factory=list)    # çözümlenmiş sistem içi ebeveynler
    yapici: int = 0                                   # yapıcı (constructor) sayısı
    public_yapici: int = 0


@dataclass
class Baglam:
    """Bir tipin içinde geçen ad referanslarını çözmek için gereken bilgi."""
    paket: str
    tekil_importlar: dict       # basit ad -> fqn
    joker_importlar: list       # paket önekleri
    kapsayanlar: list           # iç içe tipler için dıştan içe fqn listesi


# --------------------------------------------------------------------------- #
# Ayrıştırma
# --------------------------------------------------------------------------- #
def _ref_ad(ref) -> str:
    """ReferenceType düğümünü 'java.util.Map.Entry' gibi noktalı ada çevirir."""
    parcalar = []
    while ref is not None:
        parcalar.append(ref.name)
        ref = getattr(ref, "sub_type", None)
    return ".".join(parcalar)


def _imza_parcasi(tip) -> str:
    if tip is None:
        return "?"
    ad = _ref_ad(tip).split(".")[-1] if isinstance(tip, javalang.tree.ReferenceType) else tip.name
    return ad + "[]" * len(tip.dimensions or [])


def _tip_isle(dekl, paket, ctx_ust: Baglam, kapsayan: list, dosya: str, cikti: list):
    fqn = ".".join([kapsayan[-1], dekl.name]) if kapsayan else (
        f"{paket}.{dekl.name}" if paket else dekl.name)
    tur = {"ClassDeclaration": "class", "InterfaceDeclaration": "interface",
           "EnumDeclaration": "enum"}[type(dekl).__name__]
    mods = dekl.modifiers or set()
    ctx = Baglam(paket, ctx_ust.tekil_importlar, ctx_ust.joker_importlar, kapsayan + [fqn])
    tip = Tip(fqn=fqn, tur=tur, paket=paket, ust_seviye=not kapsayan, dosya=dosya,
              soyut=("abstract" in mods) or tur == "interface", ctx=ctx)

    # Ebeveynler: extends + implements
    if tur == "class":
        if dekl.extends is not None:
            tip.ebeveyn_ref.append(dekl.extends)
        tip.ebeveyn_ref += list(dekl.implements or [])
    elif tur == "interface":
        tip.ebeveyn_ref += list(dekl.extends or [])
    else:  # enum
        tip.ebeveyn_ref += list(dekl.implements or [])

    govde = dekl.body
    if tur == "enum":
        govde = (govde.declarations or []) if govde is not None else []
    for uye in govde or []:
        if isinstance(uye, javalang.tree.FieldDeclaration):
            umods = uye.modifiers or set()
            if tur == "interface":
                umods = umods | {"public", "static", "final"}
            tip.alanlar.append((uye.type, umods, len(uye.declarators)))
        elif isinstance(uye, javalang.tree.MethodDeclaration):
            umods = uye.modifiers or set()
            arayuz = tur == "interface"
            params = [p.type for p in (uye.parameters or [])]
            tip.metotlar.append(Metot(
                ad=uye.name,
                imza=(uye.name, tuple(_imza_parcasi(t) for t in params)),
                public=arayuz or "public" in umods,
                private="private" in umods,
                soyut=arayuz or "abstract" in umods,
                statik="static" in umods,
                param_tipleri=params,
            ))
        elif isinstance(uye, javalang.tree.ConstructorDeclaration):
            tip.yapici += 1
            tip.public_yapici += "public" in (uye.modifiers or set())
        elif isinstance(uye, TIP_DEKLARASYONLARI):
            _tip_isle(uye, paket, ctx_ust, kapsayan + [fqn], dosya, cikti)
    cikti.append(tip)


def kaynaklari_ayristir(kokler: list[Path]) -> tuple[list[Tip], list[str]]:
    """Verilen kaynak kök klasörlerindeki tüm .java dosyalarını ayrıştırır."""
    tipler, hatalar = [], []
    for kok in kokler:
        for yol in sorted(kok.rglob("*.java")):
            kaynak = yol.read_text(encoding="utf-8", errors="replace")
            try:
                cu = javalang.parse.parse(kaynak)
            except (javalang.parser.JavaSyntaxError, javalang.tokenizer.LexerError,
                    TypeError, IndexError, StopIteration) as e:
                hatalar.append(f"{yol.relative_to(kok)}: {type(e).__name__}")
                continue
            paket = cu.package.name if cu.package else ""
            tekil, joker = {}, []
            for imp in cu.imports or []:
                if imp.static:
                    continue
                if imp.wildcard:
                    joker.append(imp.path)
                else:
                    tekil[imp.path.split(".")[-1]] = imp.path
            ctx = Baglam(paket, tekil, joker, [])
            for dekl in cu.types or []:
                if isinstance(dekl, TIP_DEKLARASYONLARI):
                    _tip_isle(dekl, paket, ctx, [], str(yol.relative_to(kok)), tipler)
    return tipler, hatalar


# --------------------------------------------------------------------------- #
# Ad çözümleme (bir tip adının sistemdeki hangi sınıfa karşılık geldiği)
# --------------------------------------------------------------------------- #
class Cozumleyici:
    def __init__(self, tipler: list[Tip]):
        self.fqnler = {t.fqn for t in tipler}
        self.basit = defaultdict(set)
        for t in tipler:
            self.basit[t.fqn.split(".")[-1]].add(t.fqn)

    def coz(self, ad: str, ctx: Baglam) -> str | None:
        if ad in self.fqnler:
            return ad
        ilk, *kalan = ad.split(".")
        ek = ("." + ".".join(kalan)) if kalan else ""
        adaylar = [k + "." + ilk for k in reversed(ctx.kapsayanlar)]
        if ilk in ctx.tekil_importlar:
            adaylar.append(ctx.tekil_importlar[ilk])
        adaylar.append(f"{ctx.paket}.{ilk}" if ctx.paket else ilk)
        adaylar += [j + "." + ilk for j in ctx.joker_importlar]
        for a in adaylar:
            if a + ek in self.fqnler:
                return a + ek
        # Açıkça sistem dışından import edilmişse (ör. java.util.List) sistem sınıfı değildir
        if ilk in ctx.tekil_importlar:
            return None
        # Son çare: sistemde bu basit adla tek bir tip varsa (ör. üst sınıftan kalıtılan iç tip)
        son = ad.split(".")[-1]
        if len(self.basit.get(son, ())) == 1:
            return next(iter(self.basit[son]))
        return None

    def ref_tipleri(self, dugum, ctx: Baglam) -> set[str]:
        """Bir tip düğümündeki (generic argümanlar dahil) tüm sistem sınıflarını döndürür."""
        bulunan = set()
        if not isinstance(dugum, javalang.tree.ReferenceType):
            return bulunan
        c = self.coz(_ref_ad(dugum), ctx)
        if c:
            bulunan.add(c)
        alt = dugum
        while alt is not None:
            for arg in getattr(alt, "arguments", None) or []:
                if getattr(arg, "type", None) is not None:
                    bulunan |= self.ref_tipleri(arg.type, ctx)
            alt = getattr(alt, "sub_type", None)
        return bulunan


# --------------------------------------------------------------------------- #
# Metrik hesaplama
# --------------------------------------------------------------------------- #
def metrikleri_hesapla(tipler: list[Tip]) -> pd.DataFrame:
    coz = Cozumleyici(tipler)
    harita = {t.fqn: t for t in tipler}

    # 1) Kalıtım grafı (yalnızca sistem içi ebeveynler)
    cocuklar = defaultdict(set)
    for t in tipler:
        for ref in t.ebeveyn_ref:
            # ebeveyn adları, tipin dış bağlamında çözülür
            dis = Baglam(t.ctx.paket, t.ctx.tekil_importlar, t.ctx.joker_importlar,
                         t.ctx.kapsayanlar[:-1])
            p = coz.coz(_ref_ad(ref), dis)
            if p and p != t.fqn:
                t.ebeveynler.append(p)
                cocuklar[p].add(t.fqn)

    def atalar(fqn, gorulen=None):
        gorulen = set() if gorulen is None else gorulen
        for p in harita[fqn].ebeveynler:
            if p not in gorulen:
                gorulen.add(p)
                atalar(p, gorulen)
        return gorulen

    def torunlar(fqn, gorulen=None):
        gorulen = set() if gorulen is None else gorulen
        for c in cocuklar.get(fqn, ()):
            if c not in gorulen:
                gorulen.add(c)
                torunlar(c, gorulen)
        return gorulen

    def sinif_ata_zinciri(t: Tip):
        """extends zinciri boyunca (yalnızca sınıflar) üst sınıflar, yakından uzağa."""
        zincir, simdiki = [], t
        while True:
            ust = next((p for p in simdiki.ebeveynler
                        if harita[p].tur == "class" and harita[p].fqn not in zincir), None)
            if ust is None:
                break
            zincir.append(ust)
            simdiki = harita[ust]
        return zincir

    satirlar = []
    for t in tipler:
        sinif_mi = t.tur in ("class", "enum")
        ana = len(atalar(t.fqn))

        # DAM
        top_alan = sum(n for _, _, n in t.alanlar)
        gizli_alan = sum(n for _, m, n in t.alanlar if "private" in m or "protected" in m)
        dam = gizli_alan / top_alan if (sinif_mi and top_alan) else np.nan

        # MOA: kullanıcı tanımlı tipte (static olmayan) alan sayısı
        moa = (sum(n for tip, m, n in t.alanlar
                   if "static" not in m and coz.ref_tipleri(tip, t.ctx) - {t.fqn})
               if sinif_mi else np.nan)

        # DCC: alanlar + metot parametreleri ile bağlanılan farklı sistem sınıfları
        bagli = set()
        for tip, _, _ in t.alanlar:
            bagli |= coz.ref_tipleri(tip, t.ctx)
        for m in t.metotlar:
            for p in m.param_tipleri:
                bagli |= coz.ref_tipleri(p, t.ctx)
        bagli.discard(t.fqn)
        dcc = len(bagli)

        # CAM: Σ|P_m| / (|M|·|P|)   (P: sınıftaki farklı parametre tipleri)
        p_m = [{_imza_parcasi(p) for p in m.param_tipleri} for m in t.metotlar]
        P = set().union(*p_m) if p_m else set()
        cam = (sum(len(s) for s in p_m) / (len(t.metotlar) * len(P))) if P else np.nan

        # NOP: soyut metotlar + bir alt tipte ezilen (override) metotlar
        alt_imzalar = set()
        for d in torunlar(t.fqn):
            alt_imzalar |= {m.imza for m in harita[d].metotlar}
        nop = sum(1 for m in t.metotlar
                  if not m.statik and not m.private and (m.soyut or m.imza in alt_imzalar))

        # MFA: kalıtılan (ezilmemiş, private olmayan) metotlar / erişilebilir tüm metotlar
        if sinif_mi:
            tanimli = {m.imza for m in t.metotlar}
            kalitilan = set()
            for ata in sinif_ata_zinciri(t):
                for m in harita[ata].metotlar:
                    if not m.private and not m.statik and m.imza not in tanimli:
                        kalitilan.add(m.imza)
            toplam = len(kalitilan) + len(tanimli)
            mfa = len(kalitilan) / toplam if toplam else 0.0
        else:
            mfa = np.nan

        satirlar.append({
            "fqn": t.fqn, "tur": t.tur, "ust_seviye": t.ust_seviye, "soyut": t.soyut,
            "dosya": t.dosya,
            "ANA": ana, "DAM": dam, "DCC": dcc, "CAM": cam, "MOA": moa, "MFA": mfa,
            "NOP": nop, "CIS": sum(m.public for m in t.metotlar), "NOM": len(t.metotlar),
            "alt_tip_sayisi": len(cocuklar.get(t.fqn, ())),
            "alan_sayisi": top_alan, "gizli_alan_sayisi": gizli_alan,
            "yapici_sayisi": t.yapici, "public_yapici_sayisi": t.public_yapici,
        })

    df = pd.DataFrame(satirlar)
    kokler = {t.fqn for t in tipler if not t.ebeveynler}
    df["hiyerarsi_koku"] = df["fqn"].isin(kokler) & (df["alt_tip_sayisi"] > 0)
    return df


def sistem_ozeti(df: pd.DataFrame) -> dict:
    """Sınıf düzeyindeki metrikleri QMOOD sistem düzeyi tasarım metriklerine toplar."""
    return {
        "DSC": len(df),
        "NOH": int(df["hiyerarsi_koku"].sum()),
        "ANA": df["ANA"].mean(),
        "DAM": df["DAM"].mean(),     # NaN'lar (alanı olmayanlar) otomatik dışlanır
        "DCC": df["DCC"].mean(),
        "CAM": df["CAM"].mean(),
        "MOA": df["MOA"].mean(),
        "MFA": df["MFA"].mean(),
        "NOP": df["NOP"].mean(),
        "CIS": df["CIS"].mean(),
        "NOM": df["NOM"].mean(),
    }
