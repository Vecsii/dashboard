"""
8_regresszio.py
===============
BVB Elemzési Projekt – Lineáris regresszió

Feladatok:
  1. Egyszerű lineáris regressziók (1-1 változó)
  2. Többváltozós lineáris regresszió (OLS)
  3. Modell diagnosztika (R², RMSE, residuálok)
  4. Eredmények mentése + grafikonok

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\regresszio_eredmenyek.txt
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
import os
import warnings
warnings.filterwarnings("ignore")

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "regresszio_eredmenyek.txt")

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

print("=" * 60)
print("8. REGRESSZIÓS ELEMZÉS – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

print(f"\n📥 Betöltve: {len(df)} sor")

# Elemzési adatok (NaN nélkül)
elemzes = df[["bet_zaro", "eur_ron", "inflacio", "alapkamat"]].dropna()
print(f"   Elemzési sorok (NaN nélkül): {len(elemzes)}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. EGYSZERŰ LINEÁRIS REGRESSZIÓK
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("EGYSZERŰ LINEÁRIS REGRESSZIÓK")
print("=" * 60)

egyszeruek = [
    ("eur_ron",   "EUR/RON árfolyam"),
    ("inflacio",  "Infláció (HICP, havi %)"),
    ("alapkamat", "NBR alapkamat (%)"),
]

egyszerу_eredmenyek = []

for x_oszlop, nev in egyszeruek:
    X = elemzes[[x_oszlop]].values
    y = elemzes["bet_zaro"].values

    model = LinearRegression()
    model.fit(X, y)
    y_pred = model.predict(X)

    r2   = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    slope     = model.coef_[0]
    intercept = model.intercept_

    egyszerу_eredmenyek.append({
        "mutato": nev,
        "meredekseg": round(slope, 4),
        "tengelymetszet": round(intercept, 2),
        "R2": round(r2, 4),
        "RMSE": round(rmse, 2),
    })

    print(f"\n   {nev}")
    print(f"   BET = {slope:.2f} × {x_oszlop} + {intercept:.2f}")
    print(f"   R²  = {r2:.4f}  |  RMSE = {rmse:.2f} pont")

    if r2 >= 0.6:
        print(f"   → A modell a BET variancia {r2*100:.1f}%-át magyarázza")
    else:
        print(f"   → Gyenge magyarázó erő önmagában")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TÖBBVÁLTOZÓS OLS REGRESSZIÓ
#    Függő változó  : BET záróérték
#    Független változók: EUR/RON, infláció, alapkamat
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TÖBBVÁLTOZÓS OLS REGRESSZIÓ")
print("=" * 60)

X_multi = elemzes[["eur_ron", "inflacio", "alapkamat"]]
y_multi = elemzes["bet_zaro"]

# statsmodels OLS (részletes statisztikákkal)
X_sm = sm.add_constant(X_multi)
ols_model = sm.OLS(y_multi, X_sm).fit()

print(ols_model.summary())

# sklearn metrikák
y_pred_multi = ols_model.predict(X_sm)
rmse_multi = np.sqrt(mean_squared_error(y_multi, y_pred_multi))
print(f"\n   RMSE = {rmse_multi:.2f} pont")


# ─────────────────────────────────────────────────────────────────────────────
# 5. STANDARDIZÁLT EGYÜTTHATÓK (Beta koefficiensek)
#    Megmutatja, melyik változónak van RELATÍVE nagyobb hatása
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STANDARDIZÁLT BÉTA EGYÜTTHATÓK")
print("=" * 60)

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_multi)
y_scaled = scaler.fit_transform(y_multi.values.reshape(-1, 1)).ravel()

beta_model = LinearRegression()
beta_model.fit(X_scaled, y_scaled)

print(f"\n   {'Változó':<25} {'Beta':>8}")
print("   " + "-" * 35)
for nev, beta in zip(["EUR/RON", "Infláció", "Alapkamat"], beta_model.coef_):
    print(f"   {nev:<25} {beta:>8.4f}")
print("\n   (Nagyobb abszolút érték = nagyobb relatív hatás)")


# ─────────────────────────────────────────────────────────────────────────────
# 6. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

# --- 6a. Egyszerű regressziók (3 panel) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
szinek = ["tab:blue", "tab:orange", "tab:red"]

for ax, (x_oszlop, nev), szin in zip(axes, egyszeruek, szinek):
    X = elemzes[x_oszlop]
    y = elemzes["bet_zaro"]
    m, b, r, p, _ = stats.linregress(X, y)
    x_line = np.linspace(X.min(), X.max(), 100)

    ax.scatter(X, y, alpha=0.15, s=6, color=szin)
    ax.plot(x_line, m * x_line + b, color="black", linewidth=2)
    ax.set_xlabel(nev)
    ax.set_ylabel("BET záróérték (pont)")
    ax.set_title(f"R² = {r**2:.3f}")
    ax.grid(True, alpha=0.3)

fig.suptitle("Egyszerű lineáris regressziók – BET index vs Makrogazdasági mutatók", y=1.02)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "05_egyszerу_regressziok.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 6b. Többváltozós: tényleges vs becsült értékek ---
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(df["datum"], y_multi.values, color="tab:blue",
        linewidth=1.0, label="Tényleges BET", alpha=0.8)
ax.plot(elemzes.index.map(lambda i: df.loc[i, "datum"]),
        y_pred_multi, color="tab:red",
        linewidth=1.0, label="Becsült BET (OLS)", alpha=0.8, linestyle="--")
ax.set_title(f"Többváltozós OLS – Tényleges vs Becsült BET záróérték\nR² = {ols_model.rsquared:.4f}")
ax.set_ylabel("BET (pont)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "06_ols_tenyleges_becsult.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 6c. Residuálok idősorban ---
residualok = y_multi.values - y_pred_multi

fig, axes = plt.subplots(2, 1, figsize=(14, 8))

axes[0].plot(elemzes.index, residualok, color="gray", linewidth=0.8, alpha=0.7)
axes[0].axhline(0, color="red", linewidth=1.2, linestyle="--")
axes[0].set_title("Residuálok idősorban")
axes[0].set_ylabel("Residuál (pont)")
axes[0].grid(True, alpha=0.3)

axes[1].hist(residualok, bins=60, color="tab:blue", alpha=0.7, edgecolor="white")
axes[1].set_title("Residuálok eloszlása")
axes[1].set_xlabel("Residuál (pont)")
axes[1].set_ylabel("Gyakoriság")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "07_residualok.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 6d. Beta együtthatók oszlopdiagram ---
fig, ax = plt.subplots(figsize=(7, 4))
beta_nevek = ["EUR/RON", "Infláció", "Alapkamat"]
beta_ert   = beta_model.coef_
szinek_bar = ["tab:blue" if b > 0 else "tab:red" for b in beta_ert]
bars = ax.bar(beta_nevek, beta_ert, color=szinek_bar, edgecolor="white", width=0.5)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_title("Standardizált béta együtthatók\n(relatív hatás nagysága)")
ax.set_ylabel("Beta")
for bar, val in zip(bars, beta_ert):
    ax.text(bar.get_x() + bar.get_width()/2,
            val + 0.01 * np.sign(val),
            f"{val:.3f}", ha="center", va="bottom" if val > 0 else "top", fontsize=11)
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "08_beta_egytthatuk.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. EREDMÉNYEK MENTÉSE SZÖVEGFÁJLBA
# ─────────────────────────────────────────────────────────────────────────────

with open(KIMENET, "w", encoding="utf-8") as f:
    f.write("REGRESSZIÓS ELEMZÉS – BVB Elemzési Projekt\n")
    f.write("=" * 60 + "\n\n")
    f.write("EGYSZERŰ REGRESSZIÓK\n")
    f.write("-" * 40 + "\n")
    for e in egyszerу_eredmenyek:
        f.write(f"{e['mutato']}\n")
        f.write(f"  Meredekség: {e['meredekseg']}\n")
        f.write(f"  R²        : {e['R2']}\n")
        f.write(f"  RMSE      : {e['RMSE']} pont\n\n")
    f.write("\nTÖBBVÁLTOZÓS OLS\n")
    f.write("-" * 40 + "\n")
    f.write(str(ols_model.summary()))
    f.write(f"\n\nRMSE = {rmse_multi:.2f} pont\n")

print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)
print(f"""
Egyszerű regressziók R²:
  EUR/RON   : {egyszerу_eredmenyek[0]['R2']:.4f}
  Infláció  : {egyszerу_eredmenyek[1]['R2']:.4f}
  Alapkamat : {egyszerу_eredmenyek[2]['R2']:.4f}

Többváltozós OLS R²  : {ols_model.rsquared:.4f}
Korrigált R²         : {ols_model.rsquared_adj:.4f}
RMSE                 : {rmse_multi:.2f} pont

Standardizált béta együtthatók:
  EUR/RON   : {beta_model.coef_[0]:.4f}
  Infláció  : {beta_model.coef_[1]:.4f}
  Alapkamat : {beta_model.coef_[2]:.4f}

Következő lépés: 9_var_modell.py
""")