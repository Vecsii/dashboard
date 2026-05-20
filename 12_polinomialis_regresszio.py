"""
12_polinomialis_regresszio.py
=============================
BVB Elemzési Projekt – Polinomiális regresszió

Feladatok:
  1. Polinomiális regresszió (fok: 2, 3) minden mutatóra
  2. Összehasonlítás a lineáris (OLS) modellel
  3. Többváltozós polinomiális modell
  4. Eredmények mentése + grafikonok

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\polinomialis_eredmenyek.txt
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.pipeline import Pipeline
import os

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "polinomialis_eredmenyek.txt")

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

print("=" * 60)
print("12. POLINOMIÁLIS REGRESSZIÓ – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

elemzes = df[["bet_zaro", "eur_ron", "inflacio", "alapkamat"]].dropna()

print(f"\n📥 Betöltve: {len(elemzes)} sor")


# ─────────────────────────────────────────────────────────────────────────────
# 3. EGYSZERŰ POLINOMIÁLIS REGRESSZIÓK (fok: 1, 2, 3)
#    Minden mutatóra külön-külön
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("EGYSZERŰ POLINOMIÁLIS REGRESSZIÓK")
print("=" * 60)

mutatók = [
    ("eur_ron",   "EUR/RON árfolyam"),
    ("inflacio",  "Infláció (HICP, havi %)"),
    ("alapkamat", "NBR alapkamat (%)"),
]

eredmenyek = []

for x_oszlop, nev in mutatók:
    print(f"\n   {nev}")
    print(f"   {'Fok':<6} {'R²':>8} {'RMSE':>10} {'AIC':>12}")
    print("   " + "-" * 38)

    X = elemzes[[x_oszlop]].values
    y = elemzes["bet_zaro"].values
    n = len(y)

    for fok in [1, 2, 3]:
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=fok, include_bias=False)),
            ("reg",  LinearRegression())
        ])
        pipe.fit(X, y)
        y_pred = pipe.predict(X)

        r2   = r2_score(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        k    = fok + 1  # paraméterek száma
        # AIC közelítés: n*log(RSS/n) + 2k
        rss  = np.sum((y - y_pred) ** 2)
        aic  = n * np.log(rss / n) + 2 * k

        eredmenyek.append({
            "mutato": nev,
            "fok": fok,
            "R2": round(r2, 4),
            "RMSE": round(rmse, 2),
            "AIC": round(aic, 2),
        })

        print(f"   {fok:<6} {r2:>8.4f} {rmse:>10.2f} {aic:>12.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. TÖBBVÁLTOZÓS POLINOMIÁLIS MODELL
#    EUR/RON + infláció + alapkamat → BET (fok: 2)
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("TÖBBVÁLTOZÓS POLINOMIÁLIS REGRESSZIÓ (fok: 2)")
print("=" * 60)

X_multi = elemzes[["eur_ron", "inflacio", "alapkamat"]].values
y_multi = elemzes["bet_zaro"].values
n = len(y_multi)

multi_eredmenyek = {}

for fok in [1, 2, 3]:
    pipe = Pipeline([
        ("poly", PolynomialFeatures(degree=fok, include_bias=False)),
        ("reg",  LinearRegression())
    ])
    pipe.fit(X_multi, y_multi)
    y_pred = pipe.predict(X_multi)

    r2   = r2_score(y_multi, y_pred)
    rmse = np.sqrt(mean_squared_error(y_multi, y_pred))
    k    = pipe.named_steps["poly"].n_output_features_
    rss  = np.sum((y_multi - y_pred) ** 2)
    aic  = n * np.log(rss / n) + 2 * k

    multi_eredmenyek[fok] = {
        "r2": r2, "rmse": rmse, "aic": aic,
        "n_features": k, "y_pred": y_pred
    }

    print(f"\n   Fok={fok}  |  Változók száma: {k}")
    print(f"   R²   = {r2:.4f}")
    print(f"   RMSE = {rmse:.2f} pont")
    print(f"   AIC  = {aic:.2f}")

# Lineáris vs legjobb polinomiális összehasonlítás
print("\n" + "=" * 60)
print("ÖSSZEHASONLÍTÁS – Lineáris vs Polinomiális")
print("=" * 60)
print(f"\n   {'Modell':<30} {'R²':>8} {'RMSE':>10} {'AIC':>12}")
print("   " + "-" * 52)
for fok, ered in multi_eredmenyek.items():
    nev = f"Többváltozós (fok={fok})"
    print(f"   {nev:<30} {ered['r2']:>8.4f} {ered['rmse']:>10.2f} {ered['aic']:>12.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

# --- 5a. Egyszerű polinomiális illesztések (3x3 panel) ---
fig, axes = plt.subplots(3, 3, figsize=(16, 12))
szinek = {1: "tab:blue", 2: "tab:orange", 3: "tab:red"}
foknevek = {1: "Lineáris", 2: "Másodfokú", 3: "Harmadfokú"}

for sor, (x_oszlop, nev) in enumerate(mutatók):
    X = elemzes[[x_oszlop]].values
    y = elemzes["bet_zaro"].values
    x_line = np.linspace(X.min(), X.max(), 300).reshape(-1, 1)

    for oszlop, fok in enumerate([1, 2, 3]):
        ax = axes[sor, oszlop]
        pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=fok, include_bias=False)),
            ("reg",  LinearRegression())
        ])
        pipe.fit(X, y)
        y_line = pipe.predict(x_line)
        r2 = r2_score(y, pipe.predict(X))

        ax.scatter(X, y, alpha=0.15, s=5, color="gray")
        ax.plot(x_line, y_line, color=szinek[fok], linewidth=2)
        ax.set_title(f"{foknevek[fok]}\n{nev[:15]}  R²={r2:.3f}")
        ax.set_xlabel(x_oszlop)
        ax.set_ylabel("BET záró" if oszlop == 0 else "")
        ax.grid(True, alpha=0.3)

plt.suptitle("Polinomiális regressziók – BET index vs Makrogazdasági mutatók",
             y=1.01, fontsize=13)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "15_polinomialis_egyszerу.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 5b. Többváltozós: tényleges vs becsült (fok=1,2,3) ---
fig, axes = plt.subplots(3, 1, figsize=(14, 12))

for i, (fok, ered) in enumerate(multi_eredmenyek.items()):
    ax = axes[i]
    ax.plot(df["datum"].iloc[:len(y_multi)],
            y_multi, color="tab:blue", linewidth=0.8,
            label="Tényleges BET", alpha=0.8)
    ax.plot(df["datum"].iloc[:len(y_multi)],
            ered["y_pred"], color=szinek[fok], linewidth=0.8,
            linestyle="--", label=f"Becsült (fok={fok})", alpha=0.8)
    ax.set_title(f"Többváltozós polinomiális (fok={fok})  "
                 f"R²={ered['r2']:.4f}  RMSE={ered['rmse']:.0f} pt")
    ax.set_ylabel("BET (pont)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

plt.suptitle("Többváltozós polinomiális regresszió – Tényleges vs Becsült BET",
             y=1.01, fontsize=13)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "16_polinomialis_tobbvaltozos.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 5c. R² összehasonlító oszlopdiagram ---
fig, ax = plt.subplots(figsize=(10, 5))

mutatо_nevek  = [e["mutato"][:15] + f" (fok={e['fok']})" for e in eredmenyek]
r2_ertekek    = [e["R2"] for e in eredmenyek]
szinek_bar    = []
for e in eredmenyek:
    if e["fok"] == 1:   szinek_bar.append("tab:blue")
    elif e["fok"] == 2: szinek_bar.append("tab:orange")
    else:               szinek_bar.append("tab:red")

bars = ax.barh(mutatо_nevek, r2_ertekek, color=szinek_bar,
               alpha=0.8, edgecolor="white")
ax.axvline(0.7, color="gray", linewidth=1.0, linestyle="--", label="R²=0.70")
ax.set_xlabel("R²")
ax.set_title("R² összehasonlítás – Lineáris vs Polinomiális regressziók")
ax.legend()
ax.grid(True, alpha=0.3, axis="x")

for bar, val in zip(bars, r2_ertekek):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)

plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "17_r2_összehasonlitas.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. EREDMÉNYEK MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

with open(KIMENET, "w", encoding="utf-8") as f:
    f.write("POLINOMIÁLIS REGRESSZIÓ – BVB Elemzési Projekt\n")
    f.write("=" * 60 + "\n\n")
    f.write("EGYSZERŰ MODELLEK\n")
    f.write("-" * 40 + "\n")
    for e in eredmenyek:
        f.write(f"{e['mutato']} (fok={e['fok']}):  "
                f"R²={e['R2']}  RMSE={e['RMSE']}  AIC={e['AIC']}\n")
    f.write("\nTÖBBVÁLTOZÓS MODELLEK\n")
    f.write("-" * 40 + "\n")
    for fok, ered in multi_eredmenyek.items():
        f.write(f"Fok={fok}:  R²={ered['r2']:.4f}  "
                f"RMSE={ered['rmse']:.2f}  AIC={ered['aic']:.2f}\n")

print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)

legjobb_fok = max(multi_eredmenyek, key=lambda f: multi_eredmenyek[f]["r2"])
print(f"""
Többváltozós modellek:
  Lineáris (fok=1) : R²={multi_eredmenyek[1]['r2']:.4f}  RMSE={multi_eredmenyek[1]['rmse']:.2f}
  Másodfokú (fok=2): R²={multi_eredmenyek[2]['r2']:.4f}  RMSE={multi_eredmenyek[2]['rmse']:.2f}
  Harmadfokú (fok=3): R²={multi_eredmenyek[3]['r2']:.4f}  RMSE={multi_eredmenyek[3]['rmse']:.2f}

Legjobb R² alapján: fok={legjobb_fok}

Értelmezés:
  Ha a magasabb fokú modell lényegesen jobb R²-t ad,
  az összefüggések nemlineárisak.
  Ha alig jobb, a lineáris modell elegendő (Occam borotvája).

Következő lépés: 13_lstm.py
""")