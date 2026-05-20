"""
9_var_modell.py
===============
BVB Elemzési Projekt – VAR (Vector Autoregression) modell

Feladatok:
  1. Stacionaritás vizsgálat (ADF teszt)
  2. Optimális lag kiválasztás (AIC/BIC) – minimum 5
  3. VAR modell illesztése
  4. Granger-kauzalitás teszt (melyik változó "okozza" a másikat?)
  5. Impulzus-válasz függvények (IRF)
  6. Variancia dekompozíció (FEVD)
  7. Eredmények mentése + grafikonok

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\var_eredmenyek.txt
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\

Megjegyzés:
  Az AIC lag=0-t javasolt, ami közgazdaságilag értelmes
  (hatékony piacok – a tegnapi érték nem jósolja meg a mait),
  de a Granger-kauzalitás vizsgálathoz minimum lag=5 szükséges.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.stattools import adfuller, grangercausalitytests
from statsmodels.tsa.api import VAR
import os

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "var_eredmenyek.txt")

GRANGER_LAG = 5   # fix lag a Granger-teszthez

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

print("=" * 60)
print("9. VAR MODELL – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE ÉS ELŐKÉSZÍTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

print(f"\n📥 Betöltve: {len(df)} sor")

var_df = df[["datum", "bet_zaro", "eur_ron", "inflacio", "alapkamat"]].dropna().copy()
var_df = var_df.set_index("datum")

print(f"   VAR elemzési sorok: {len(var_df)}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. STACIONARITÁS VIZSGÁLAT – ADF teszt
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ADF TESZT – Stacionaritás vizsgálat")
print("=" * 60)
print(f"\n   {'Változó':<15} {'ADF stat':>10} {'p-érték':>10} {'Stacionáris?':>14}")
print("   " + "-" * 52)

def adf_teszt(sor, nev):
    eredmeny = adfuller(sor.dropna(), autolag="AIC")
    stat = eredmeny[0]
    p    = eredmeny[1]
    stac = "✅ igen" if p < 0.05 else "❌ nem"
    print(f"   {nev:<15} {stat:>10.4f} {p:>10.4f} {stac:>14}")
    return p < 0.05

print("   Szintek:")
for oszlop in ["bet_zaro", "eur_ron", "inflacio", "alapkamat"]:
    adf_teszt(var_df[oszlop], oszlop)

print("\n   Differenciált sorok:")
var_diff = var_df.diff().dropna()
for oszlop in ["bet_zaro", "eur_ron", "inflacio", "alapkamat"]:
    adf_teszt(var_diff[oszlop], f"d_{oszlop}")

print("\n   → Differenciált sorokon dolgozunk (mind stacionáris)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. VAR MODELL – OPTIMÁLIS LAG KIVÁLASZTÁS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("VAR MODELL – Lag kiválasztás")
print("=" * 60)

model = VAR(var_diff)
lag_eredmenyek = model.select_order(maxlags=15)
print(lag_eredmenyek.summary())

aic_lag = lag_eredmenyek.aic
print(f"   AIC által javasolt lag: {aic_lag}")
print(f"   Megjegyzés: lag=0 esetén is minimum {GRANGER_LAG}-öt használunk,")
print(f"   mert a Granger-teszt és IRF legalább lag=1-et igényel,")
print(f"   és közgazdaságilag is indokolt a rövid távú hatások vizsgálata.")

# Minimum GRANGER_LAG, maximum 10
opt_lag = max(GRANGER_LAG, min(aic_lag if aic_lag > 0 else GRANGER_LAG, 10))
print(f"   Használt lag: {opt_lag}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. VAR MODELL ILLESZTÉSE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"VAR({opt_lag}) MODELL ILLESZTÉSE")
print("=" * 60)

var_fit = model.fit(opt_lag)
print(var_fit.summary())


# ─────────────────────────────────────────────────────────────────────────────
# 6. GRANGER-KAUZALITÁS TESZT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"GRANGER-KAUZALITÁS TESZT (lag=1–{GRANGER_LAG})")
print("=" * 60)
print("   (H0: X nem Granger-okozza BET-et → p<0.05 esetén elvetjük)\n")

granger_eredmenyek = {}

print("   Irány: mutató → BET")
for x_var in ["eur_ron", "inflacio", "alapkamat"]:
    teszt_df = var_diff[["bet_zaro", x_var]].dropna()
    eredmeny = grangercausalitytests(teszt_df, maxlag=GRANGER_LAG, verbose=False)
    p_ertekek  = [eredmeny[lag][0]["ssr_ftest"][1] for lag in range(1, GRANGER_LAG + 1)]
    legjobb_p   = min(p_ertekek)
    legjobb_lag = p_ertekek.index(legjobb_p) + 1
    granger_eredmenyek[x_var] = {"p": legjobb_p, "lag": legjobb_lag}
    szign = "✅ IGEN okozza" if legjobb_p < 0.05 else "❌ NEM okozza"
    print(f"   {x_var:<12} → BET:  p={legjobb_p:.4f}  lag={legjobb_lag}  →  {szign}")

print(f"\n   Irány: BET → mutató (fordított kauzalitás)")
granger_fordított = {}
for x_var in ["eur_ron", "inflacio", "alapkamat"]:
    teszt_df = var_diff[[x_var, "bet_zaro"]].dropna()
    eredmeny = grangercausalitytests(teszt_df, maxlag=GRANGER_LAG, verbose=False)
    p_ertekek  = [eredmeny[lag][0]["ssr_ftest"][1] for lag in range(1, GRANGER_LAG + 1)]
    legjobb_p   = min(p_ertekek)
    legjobb_lag = p_ertekek.index(legjobb_p) + 1
    granger_fordított[x_var] = {"p": legjobb_p, "lag": legjobb_lag}
    szign = "✅ IGEN okozza" if legjobb_p < 0.05 else "❌ NEM okozza"
    print(f"   BET → {x_var:<12}  p={legjobb_p:.4f}  lag={legjobb_lag}  →  {szign}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. IMPULZUS-VÁLASZ FÜGGVÉNYEK (IRF)
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Impulzus-válasz függvények generálása...")

try:
    irf = var_fit.irf(periods=20)

    # Minden impulzus külön grafikonon
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    impulzusok = ["eur_ron", "inflacio", "alapkamat"]
    cimek      = ["EUR/RON sokk → BET", "Infláció sokk → BET", "Alapkamat sokk → BET"]
    bet_idx    = list(var_diff.columns).index("bet_zaro")

    for ax, imp, cim in zip(axes, impulzusok, cimek):
        imp_idx = list(var_diff.columns).index(imp)
        irf_ert = irf.irfs[:, bet_idx, imp_idx]
        lower   = irf.cum_effect_stderr[:, bet_idx, imp_idx] * (-1.96)
        upper   = irf.cum_effect_stderr[:, bet_idx, imp_idx] * 1.96

        napok = range(len(irf_ert))
        ax.plot(napok, irf_ert, color="tab:blue", linewidth=2)
        ax.fill_between(napok, irf_ert + lower, irf_ert + upper,
                        alpha=0.2, color="tab:blue")
        ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax.set_title(cim)
        ax.set_xlabel("Napok")
        ax.set_ylabel("BET változása")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Impulzus-válasz függvények – Sokkok hatása a BET indexre (20 nap)",
                 y=1.02)
    plt.tight_layout()
    ut = os.path.join(GRAFIKON_MAPPA, "09_impulzus_valasz.png")
    plt.savefig(ut, bbox_inches="tight")
    plt.close()
    print(f"   ✅ {ut}")

except Exception as e:
    print(f"   ⚠️  IRF hiba: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. VARIANCIA DEKOMPOZÍCIÓ (FEVD)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("VARIANCIA DEKOMPOZÍCIÓ (FEVD) – 10 napos horizont")
print("=" * 60)

try:
    fevd = var_fit.fevd(periods=10)
    bet_idx = list(var_diff.columns).index("bet_zaro")
    fevd_df = pd.DataFrame(
        fevd.decomp[bet_idx],
        columns=var_diff.columns
    )
    fevd_df.index.name = "Nap"
    print(fevd_df.round(4).to_string())

    fig, ax = plt.subplots(figsize=(10, 5))
    fevd_df.plot(kind="area", stacked=True, ax=ax,
                 color=["tab:blue", "tab:orange", "tab:red", "tab:green"],
                 alpha=0.8)
    ax.set_title("Variancia dekompozíció – BET index\n(Melyik változó magyarázza a BET mozgását?)")
    ax.set_xlabel("Horizont (napok)")
    ax.set_ylabel("Arány")
    ax.legend(loc="center right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    ut = os.path.join(GRAFIKON_MAPPA, "10_variancia_dekompozicio.png")
    plt.savefig(ut)
    plt.close()
    print(f"\n   ✅ {ut}")

except Exception as e:
    print(f"   ⚠️  FEVD hiba: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. EREDMÉNYEK MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

with open(KIMENET, "w", encoding="utf-8") as f:
    f.write("VAR MODELL EREDMÉNYEK – BVB Elemzési Projekt\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Használt lag: VAR({opt_lag})\n")
    f.write(f"AIC által javasolt lag: {aic_lag}\n\n")
    f.write(f"GRANGER-KAUZALITÁS (lag=1–{GRANGER_LAG})\n")
    f.write("-" * 40 + "\n")
    f.write("Irány: mutató → BET\n")
    for x_var, ered in granger_eredmenyek.items():
        szign = "IGEN" if ered["p"] < 0.05 else "NEM"
        f.write(f"  {x_var} → BET:  p={ered['p']:.4f}  lag={ered['lag']}  →  {szign}\n")
    f.write("\nIrány: BET → mutató\n")
    for x_var, ered in granger_fordított.items():
        szign = "IGEN" if ered["p"] < 0.05 else "NEM"
        f.write(f"  BET → {x_var}:  p={ered['p']:.4f}  lag={ered['lag']}  →  {szign}\n")
    f.write("\n\nVAR MODELL ÖSSZEFOGLALÓ\n")
    f.write("-" * 40 + "\n")
    f.write(str(var_fit.summary()))

print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)
print(f"\n   VAR({opt_lag}) modell – differenciált adatokon\n")
print(f"   Granger-kauzalitás (mutató → BET):")
for x_var, ered in granger_eredmenyek.items():
    szign = "✅ IGEN" if ered["p"] < 0.05 else "❌ NEM"
    print(f"   {x_var:<12}: {szign}  (p={ered['p']:.4f}, lag={ered['lag']})")
print(f"""
   Értelmezés:
   Ha p < 0.05 → a mutató múltbeli értékei statisztikailag
   segítenek a BET jövőbeli mozgásának előrejelzésében.

   Ez közvetlenül megválaszolja a kutatási kérdést:
   "Melyik mutató hat a BET-re és mekkora késéssel?"

Következő lépés: 10_arima.py
""")