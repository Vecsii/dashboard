"""
10_arima.py
===========
BVB Elemzési Projekt – ARIMA előrejelzés

Feladatok:
  1. Auto-ARIMA paraméter keresés (p, d, q)
  2. ARIMA modell illesztése
  3. 30 napos előrejelzés konfidencia intervallummal
  4. Modell diagnosztika (residuálok, Ljung-Box teszt)
  5. Train/test split – visszatesztelés (backtesting)
  6. Eredmények mentése + grafikonok

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\arima_eredmenyek.txt
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings("ignore")

from statsmodels.tsa.stattools import adfuller, acf, pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "arima_eredmenyek.txt")

ELOREJELZES_NAP = 30   # hány napot jelezzünk előre
TEST_MERЕТ      = 60   # utolsó 60 nap = teszt szett (backtesting)

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

print("=" * 60)
print("10. ARIMA ELŐREJELZÉS – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

bet = df[["datum", "bet_zaro"]].dropna().copy()
bet = bet.set_index("datum")

print(f"\n📥 Betöltve: {len(bet)} sor")
print(f"   Időszak: {bet.index.min().date()} → {bet.index.max().date()}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. STACIONARITÁS – d paraméter meghatározása
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("STACIONARITÁS – d paraméter")
print("=" * 60)

adf_szint = adfuller(bet["bet_zaro"], autolag="AIC")
adf_diff  = adfuller(bet["bet_zaro"].diff().dropna(), autolag="AIC")

print(f"\n   Szint:        ADF={adf_szint[0]:.4f}  p={adf_szint[1]:.4f}  → {'✅ stacionáris' if adf_szint[1]<0.05 else '❌ nem stacionáris'}")
print(f"   1. differencia: ADF={adf_diff[0]:.4f}  p={adf_diff[1]:.4f}  → {'✅ stacionáris' if adf_diff[1]<0.05 else '❌ nem stacionáris'}")

d = 1  # első differencia elegendő
print(f"\n   → d = {d} (első differenciálás)")


# ─────────────────────────────────────────────────────────────────────────────
# 4. ACF / PACF – p és q paraméter meghatározása
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ACF / PACF GRAFIKON – p és q meghatározása")
print("=" * 60)

bet_diff = bet["bet_zaro"].diff().dropna()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))

# ACF
acf_ert = acf(bet_diff, nlags=20, alpha=0.05)
axes[0].bar(range(len(acf_ert[0])), acf_ert[0], color="tab:blue", alpha=0.7)
axes[0].fill_between(range(len(acf_ert[0])),
                     acf_ert[1][:, 0] - acf_ert[0],
                     acf_ert[1][:, 1] - acf_ert[0],
                     alpha=0.2, color="tab:blue")
axes[0].axhline(0, color="black", linewidth=0.8)
axes[0].set_title("ACF – Mozgóátlag rend (q)")
axes[0].set_xlabel("Lag")
axes[0].set_ylabel("Autokorreláció")
axes[0].grid(True, alpha=0.3)

# PACF
pacf_ert = pacf(bet_diff, nlags=20, alpha=0.05)
axes[1].bar(range(len(pacf_ert[0])), pacf_ert[0], color="tab:orange", alpha=0.7)
axes[1].fill_between(range(len(pacf_ert[0])),
                     pacf_ert[1][:, 0] - pacf_ert[0],
                     pacf_ert[1][:, 1] - pacf_ert[0],
                     alpha=0.2, color="tab:orange")
axes[1].axhline(0, color="black", linewidth=0.8)
axes[1].set_title("PACF – Autoregresszív rend (p)")
axes[1].set_xlabel("Lag")
axes[1].set_ylabel("Parciális autokorreláció")
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "11_acf_pacf.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ Grafikon mentve: {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. ARIMA PARAMÉTER KERESÉS (grid search)
#    Kipróbáljuk p=0..3, q=0..3 kombinációkat, AIC alapján választunk
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ARIMA PARAMÉTER KERESÉS (AIC alapján)")
print("=" * 60)
print(f"\n   {'Modell':<15} {'AIC':>12}")
print("   " + "-" * 28)

legjobb_aic   = np.inf
legjobb_params = (1, 1, 1)

for p in range(0, 4):
    for q in range(0, 4):
        try:
            m = ARIMA(bet["bet_zaro"], order=(p, d, q)).fit()
            if m.aic < legjobb_aic:
                legjobb_aic    = m.aic
                legjobb_params = (p, d, q)
            print(f"   ARIMA({p},{d},{q})      {m.aic:>12.2f}")
        except Exception:
            print(f"   ARIMA({p},{d},{q})      {'– hiba':>12}")

p_opt, d_opt, q_opt = legjobb_params
print(f"\n   ✅ Legjobb modell: ARIMA({p_opt},{d_opt},{q_opt})  AIC={legjobb_aic:.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. ARIMA MODELL ILLESZTÉSE
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"ARIMA({p_opt},{d_opt},{q_opt}) MODELL")
print("=" * 60)

model = ARIMA(bet["bet_zaro"], order=(p_opt, d_opt, q_opt)).fit()
print(model.summary())


# ─────────────────────────────────────────────────────────────────────────────
# 7. MODELL DIAGNOSZTIKA – Ljung-Box teszt
#    H0: a residuálok fehér zaj (nincs autokorreláció)
#    Ha p > 0.05 → a modell jól illeszkedik
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("MODELL DIAGNOSZTIKA")
print("=" * 60)

residualok = model.resid
lb_teszt   = acorr_ljungbox(residualok, lags=[10, 20], return_df=True)
print(f"\n   Ljung-Box teszt:")
print(lb_teszt.to_string())
print(f"\n   (p > 0.05 → residuálok fehér zaj → modell megfelelő)")


# ─────────────────────────────────────────────────────────────────────────────
# 8. BACKTESTING – Train/Test split
#    Train: összes adat az utolsó TEST_MERET nap kivételével
#    Test : utolsó TEST_MERET nap
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"BACKTESTING – Utolsó {TEST_MERЕТ} nap előrejelzése")
print("=" * 60)

train = bet["bet_zaro"].iloc[:-TEST_MERЕТ]
test  = bet["bet_zaro"].iloc[-TEST_MERЕТ:]

# Train modell illesztése
train_model = ARIMA(train, order=(p_opt, d_opt, q_opt)).fit()

# Előrejelzés a teszt időszakra
forecast_test = train_model.forecast(steps=TEST_MERЕТ)
forecast_test.index = test.index

# Metrikák
rmse = np.sqrt(mean_squared_error(test, forecast_test))
mae  = mean_absolute_error(test, forecast_test)
mape = np.mean(np.abs((test.values - forecast_test.values) / test.values)) * 100

print(f"\n   RMSE : {rmse:.2f} pont")
print(f"   MAE  : {mae:.2f} pont")
print(f"   MAPE : {mape:.2f}%")
print(f"\n   Átlagos BET a teszt időszakban: {test.mean():.2f} pont")
print(f"   RMSE / Átlag = {rmse/test.mean()*100:.2f}% (relatív hiba)")


# ─────────────────────────────────────────────────────────────────────────────
# 9. 30 NAPOS ELŐREJELZÉS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"ELŐREJELZÉS – Következő {ELOREJELZES_NAP} kereskedési nap")
print("=" * 60)

forecast_obj = model.get_forecast(steps=ELOREJELZES_NAP)
forecast_mean = forecast_obj.predicted_mean
forecast_ci   = forecast_obj.conf_int(alpha=0.05)

# Dátumindex generálása (kereskedési napok)
utolso_datum = bet.index[-1]
jovobeli_datumok = pd.date_range(
    start=utolso_datum + pd.Timedelta(days=1),
    periods=ELOREJELZES_NAP,
    freq="B"  # B = business days
)
forecast_mean.index = jovobeli_datumok
forecast_ci.index   = jovobeli_datumok

print(f"\n   {'Dátum':<14} {'Becsült BET':>12} {'95% CI alsó':>12} {'95% CI felső':>12}")
print("   " + "-" * 52)
for datum, ertek in forecast_mean.items():
    also = forecast_ci.loc[datum].iloc[0]
    felso = forecast_ci.loc[datum].iloc[1]
    print(f"   {str(datum.date()):<14} {ertek:>12.2f} {also:>12.2f} {felso:>12.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

# --- 10a. Backtesting grafikon ---
fig, ax = plt.subplots(figsize=(14, 5))
utolso_200 = bet["bet_zaro"].iloc[-200:]
ax.plot(utolso_200.index, utolso_200.values,
        color="tab:blue", linewidth=1.2, label="Tényleges BET")
ax.plot(forecast_test.index, forecast_test.values,
        color="tab:red", linewidth=1.5, linestyle="--", label="Előrejelzett (backtest)")
ax.axvline(train.index[-1], color="gray", linewidth=1.0,
           linestyle=":", label="Train/Test határ")
ax.set_title(f"ARIMA({p_opt},{d_opt},{q_opt}) – Backtesting (utolsó {TEST_MERЕТ} nap)\n"
             f"RMSE={rmse:.0f} pont  |  MAPE={mape:.2f}%")
ax.set_ylabel("BET záróérték (pont)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "12_arima_backtest.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 10b. 30 napos előrejelzés ---
fig, ax = plt.subplots(figsize=(14, 5))
utolso_120 = bet["bet_zaro"].iloc[-120:]
ax.plot(utolso_120.index, utolso_120.values,
        color="tab:blue", linewidth=1.2, label="Tényleges BET")
ax.plot(forecast_mean.index, forecast_mean.values,
        color="tab:red", linewidth=2.0, label="Előrejelzés (30 nap)")
ax.fill_between(forecast_mean.index,
                forecast_ci.iloc[:, 0],
                forecast_ci.iloc[:, 1],
                alpha=0.25, color="tab:red", label="95% konfidencia")
ax.axvline(bet.index[-1], color="gray", linewidth=1.0, linestyle=":")
ax.set_title(f"ARIMA({p_opt},{d_opt},{q_opt}) – BET index előrejelzés\n"
             f"Következő {ELOREJELZES_NAP} kereskedési nap")
ax.set_ylabel("BET záróérték (pont)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "13_arima_elorejelzes.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 10c. Residuálok diagnosztika ---
fig, axes = plt.subplots(2, 2, figsize=(14, 8))

axes[0, 0].plot(residualok.index, residualok.values,
                color="gray", linewidth=0.8, alpha=0.7)
axes[0, 0].axhline(0, color="red", linewidth=1.0, linestyle="--")
axes[0, 0].set_title("Residuálok idősorban")
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].hist(residualok, bins=50, color="tab:blue",
                alpha=0.7, edgecolor="white")
axes[0, 1].set_title("Residuálok eloszlása")
axes[0, 1].grid(True, alpha=0.3)

acf_res = acf(residualok, nlags=30)
axes[1, 0].bar(range(len(acf_res)), acf_res, color="tab:blue", alpha=0.7)
axes[1, 0].axhline(1.96/np.sqrt(len(residualok)),
                   color="red", linestyle="--", linewidth=0.8)
axes[1, 0].axhline(-1.96/np.sqrt(len(residualok)),
                   color="red", linestyle="--", linewidth=0.8)
axes[1, 0].set_title("Residuálok ACF")
axes[1, 0].grid(True, alpha=0.3)

from scipy import stats as scipy_stats
scipy_stats.probplot(residualok, dist="norm", plot=axes[1, 1])
axes[1, 1].set_title("Q-Q plot (normalitás)")
axes[1, 1].grid(True, alpha=0.3)

plt.suptitle(f"ARIMA({p_opt},{d_opt},{q_opt}) – Modell diagnosztika", y=1.01)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "14_arima_diagnostika.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. EREDMÉNYEK MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

with open(KIMENET, "w", encoding="utf-8") as f:
    f.write("ARIMA ELŐREJELZÉS – BVB Elemzési Projekt\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Modell: ARIMA({p_opt},{d_opt},{q_opt})\n")
    f.write(f"AIC   : {legjobb_aic:.2f}\n\n")
    f.write(f"BACKTESTING ({TEST_MERЕТ} nap)\n")
    f.write(f"  RMSE : {rmse:.2f} pont\n")
    f.write(f"  MAE  : {mae:.2f} pont\n")
    f.write(f"  MAPE : {mape:.2f}%\n\n")
    f.write(f"ELŐREJELZÉS – következő {ELOREJELZES_NAP} nap\n")
    f.write("-" * 50 + "\n")
    f.write(f"{'Dátum':<14} {'Becsült':>10} {'CI alsó':>10} {'CI felső':>10}\n")
    for datum, ertek in forecast_mean.items():
        also  = forecast_ci.loc[datum].iloc[0]
        felso = forecast_ci.loc[datum].iloc[1]
        f.write(f"{str(datum.date()):<14} {ertek:>10.2f} {also:>10.2f} {felso:>10.2f}\n")
    f.write("\n\nMODELL ÖSSZEFOGLALÓ\n")
    f.write("-" * 50 + "\n")
    f.write(str(model.summary()))

print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 12. VÉGSŐ ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)
print(f"""
Modell    : ARIMA({p_opt},{d_opt},{q_opt})
AIC       : {legjobb_aic:.2f}

Backtesting ({TEST_MERЕТ} nap):
  RMSE    : {rmse:.2f} pont
  MAPE    : {mape:.2f}%

30 napos előrejelzés:
  Első nap: {forecast_mean.iloc[0]:.2f} pont
  Utolsó  : {forecast_mean.iloc[-1]:.2f} pont
  Trend   : {'📈 emelkedő' if forecast_mean.iloc[-1] > forecast_mean.iloc[0] else '📉 csökkenő'}

Megjegyzés:
  Az ARIMA csak az idősor saját múltján alapul.
  Makrogazdasági változók hatását a VAR modell vizsgálta.
  A szélesedő konfidencia intervallum jelzi az előrejelzés
  növekvő bizonytalanságát az idő előrehaladtával.

✅ Minden elemzés kész! Következő lépés: 11_dashboard.py
""")