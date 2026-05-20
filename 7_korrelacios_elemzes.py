"""
7_korrelacios_elemzes.py
========================
BVB Elemzési Projekt – Korrelációs elemzés

Feladatok:
  1. Pearson korreláció: EUR/RON vs BET
  2. Pearson korreláció: infláció vs BET
  3. Pearson korreláció: alapkamat vs BET
  4. Korrelációs mátrix + hőtérkép
  5. Időbeli késés (lag) vizsgálata
  6. Eredmények mentése

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\korrelacio_eredmenyek.csv
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from scipy import stats
import os

matplotlib.use("Agg")  # GUI nélküli backend (fájlba mentéshez)

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET       = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET       = os.path.join(MUNKAKONYVTAR, "korrelacio_eredmenyek.csv")

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]    = 150
plt.rcParams["font.size"]     = 11
plt.rcParams["axes.titlesize"] = 13

print("=" * 60)
print("7. KORRELÁCIÓS ELEMZÉS – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

print(f"\n📥 Betöltve: {len(df)} sor")
print(f"   Időszak: {df['datum'].min().date()} → {df['datum'].max().date()}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. PEARSON KORRELÁCIÓ – SZINTEK
#    BET záróérték vs makrogazdasági mutatók
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("PEARSON KORRELÁCIÓ – Szintek (bet_zaro vs mutatók)")
print("=" * 60)

parok_szint = [
    ("eur_ron",   "EUR/RON árfolyam"),
    ("inflacio",  "Infláció (HICP, havi %)"),
    ("alapkamat", "NBR alapkamat (%)"),
]

eredmenyek = []

for oszlop, nev in parok_szint:
    alap = df[["bet_zaro", oszlop]].dropna()
    r, p = stats.pearsonr(alap["bet_zaro"], alap[oszlop])
    n = len(alap)
    eredmenyek.append({
        "mutato": nev,
        "tipus": "szint",
        "r": round(r, 4),
        "p_ertek": round(p, 6),
        "n": n,
        "szignifikans": "igen" if p < 0.05 else "nem"
    })
    szign = "✅ szignifikáns" if p < 0.05 else "❌ nem szignifikáns"
    print(f"\n   {nev}")
    print(f"   r = {r:.4f}  |  p = {p:.6f}  |  n = {n}  →  {szign}")
    if abs(r) >= 0.7:
        print(f"   → Erős korreláció")
    elif abs(r) >= 0.4:
        print(f"   → Közepes korreláció")
    else:
        print(f"   → Gyenge korreláció")


# ─────────────────────────────────────────────────────────────────────────────
# 4. PEARSON KORRELÁCIÓ – HOZAMOK
#    Napi hozam vs mutatók változása (differenciált sorok)
#    Ez statisztikailag tisztább, mert a szintek sokszor trendek miatt
#    korreálnak egymással (spurious correlation)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("PEARSON KORRELÁCIÓ – Változások (bet_hozam vs Δmutatók)")
print("=" * 60)

df["d_eur_ron"]   = df["eur_ron"].diff()
df["d_inflacio"]  = df["inflacio"].diff()
df["d_alapkamat"] = df["alapkamat"].diff()

parok_valtozas = [
    ("d_eur_ron",   "ΔEUR/RON (napi változás)"),
    ("d_inflacio",  "Δinfláció (havi változás)"),
    ("d_alapkamat", "Δalapkamat (változás)"),
]

for oszlop, nev in parok_valtozas:
    alap = df[["bet_hozam", oszlop]].dropna()
    r, p = stats.pearsonr(alap["bet_hozam"], alap[oszlop])
    n = len(alap)
    eredmenyek.append({
        "mutato": nev,
        "tipus": "valtozas",
        "r": round(r, 4),
        "p_ertek": round(p, 6),
        "n": n,
        "szignifikans": "igen" if p < 0.05 else "nem"
    })
    szign = "✅ szignifikáns" if p < 0.05 else "❌ nem szignifikáns"
    print(f"\n   {nev}")
    print(f"   r = {r:.4f}  |  p = {p:.6f}  |  n = {n}  →  {szign}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. LAG KORRELÁCIÓ – időbeli késés vizsgálata
#    Melyik mutató hat először a BET indexre?
#    Lag 1–30 napig vizsgálva
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("LAG KORRELÁCIÓ – Időbeli késés (1–30 nap)")
print("=" * 60)

lag_eredmenyek = {}
lag_tartomany = range(0, 31)

for oszlop, nev in [("eur_ron", "EUR/RON"), ("alapkamat", "Alapkamat"), ("inflacio", "Infláció")]:
    lag_r = []
    for lag in lag_tartomany:
        shifted = df[oszlop].shift(lag)
        alap = pd.concat([df["bet_zaro"], shifted], axis=1).dropna()
        r, _ = stats.pearsonr(alap["bet_zaro"], alap[oszlop])
        lag_r.append(r)
    lag_eredmenyek[nev] = lag_r

    max_lag = lag_tartomany[np.argmax(np.abs(lag_r))]
    max_r   = lag_r[max_lag]
    print(f"\n   {nev}: legerősebb korreláció lag={max_lag} napnál  (r={max_r:.4f})")


# ─────────────────────────────────────────────────────────────────────────────
# 6. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

# --- 6a. Korrelációs mátrix hőtérkép ---
fig, ax = plt.subplots(figsize=(8, 6))
korr_matrix = df[["bet_zaro", "eur_ron", "inflacio", "alapkamat"]].corr()
korr_matrix.index   = ["BET záró", "EUR/RON", "Infláció", "Alapkamat"]
korr_matrix.columns = ["BET záró", "EUR/RON", "Infláció", "Alapkamat"]

sns.heatmap(
    korr_matrix,
    annot=True,
    fmt=".3f",
    cmap="RdYlGn",
    center=0,
    vmin=-1, vmax=1,
    square=True,
    linewidths=0.5,
    ax=ax
)
ax.set_title("Korrelációs mátrix – BET index és makrogazdasági mutatók\n(2015–2025)", pad=15)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "01_korrelacious_matrix.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 6b. Szórásdiagramok (scatter plots) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
scatter_parok = [
    ("eur_ron",   "EUR/RON (Lei/EUR)",   "tab:blue"),
    ("inflacio",  "Infláció (havi %)",   "tab:orange"),
    ("alapkamat", "Alapkamat (%)",        "tab:red"),
]

for ax, (oszlop, xlabel, szin) in zip(axes, scatter_parok):
    alap = df[["bet_zaro", oszlop]].dropna()
    r, p = stats.pearsonr(alap["bet_zaro"], alap[oszlop])
    ax.scatter(alap[oszlop], alap["bet_zaro"],
               alpha=0.2, s=8, color=szin)
    # Trendvonal
    m, b = np.polyfit(alap[oszlop], alap["bet_zaro"], 1)
    x_line = np.linspace(alap[oszlop].min(), alap[oszlop].max(), 100)
    ax.plot(x_line, m * x_line + b, color="black", linewidth=1.5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("BET záróérték")
    ax.set_title(f"r = {r:.3f}  (p={'<0.001' if p < 0.001 else f'{p:.3f}'})")
    ax.grid(True, alpha=0.3)

fig.suptitle("BET index vs Makrogazdasági mutatók – Szórásdiagramok (2015–2025)", y=1.02)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "02_scatter_plots.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 6c. Lag korreláció grafikon ---
fig, ax = plt.subplots(figsize=(10, 5))
szinek = {"EUR/RON": "tab:blue", "Alapkamat": "tab:red", "Infláció": "tab:orange"}
for nev, lag_r in lag_eredmenyek.items():
    ax.plot(list(lag_tartomany), lag_r, label=nev,
            color=szinek[nev], linewidth=2, marker="o", markersize=3)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.axvline(0, color="gray",  linewidth=0.8, linestyle=":")
ax.set_xlabel("Késés (napok száma)")
ax.set_ylabel("Pearson r")
ax.set_title("Lag korreláció – Melyik mutató hat először a BET indexre?\n(0–30 napos késés, 2015–2025)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "03_lag_korrelacio.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 6d. Idősor grafikon – BET + EUR/RON normalizálva ---
fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()

ax1.plot(df["datum"], df["bet_zaro"],    color="tab:blue",   linewidth=1.2, label="BET záró")
ax2.plot(df["datum"], df["eur_ron"],     color="tab:orange", linewidth=1.0, label="EUR/RON", alpha=0.8)

ax1.set_ylabel("BET záróérték (pont)", color="tab:blue")
ax2.set_ylabel("EUR/RON (Lei/EUR)",    color="tab:orange")
ax1.set_title("BET index és EUR/RON árfolyam – Idősor (2015–2025)")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
ax1.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "04_idosor_bet_eurron.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. EREDMÉNYEK MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

eredmenyek_df = pd.DataFrame(eredmenyek)
eredmenyek_df.to_csv(KIMENET, index=False, sep=";", decimal=",", encoding="utf-8-sig")
print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)
print(eredmenyek_df.to_string(index=False))
print("""
Értelmezési segítség:
  r > +0.7  → erős pozitív korreláció
  r < -0.7  → erős negatív korreláció
  |r| 0.4–0.7 → közepes korreláció
  |r| < 0.4   → gyenge korreláció
  p < 0.05    → statisztikailag szignifikáns

Következő lépés: 8_regresszio.py
""")