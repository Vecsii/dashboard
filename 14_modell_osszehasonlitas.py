"""
14_modell_osszehasonlitas.py
============================
BVB Elemzési Projekt – Modell összehasonlítás

Feladatok:
  1. Összes modell eredményének összegyűjtése
  2. Egységes összehasonlítási táblázat (RMSE, MAPE, R², komplexitás)
  3. Vizualizáció
  4. Következtetések

Modellek:
  1. Lineáris regresszió (OLS)         – 8_regresszio.py
  2. Polinomiális regresszió (fok=2)   – 12_polinomialis_regresszio.py
  3. Polinomiális regresszió (fok=3)   – 12_polinomialis_regresszio.py
  4. ARIMA(2,1,0)                      – 10_arima.py
  5. LSTM                              – 13_lstm.py

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\modell_osszehasonlitas.csv
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, MinMaxScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import Pipeline
from statsmodels.tsa.arima.model import ARIMA
import torch
import torch.nn as nn
import os

matplotlib.use("Agg")
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "modell_osszehasonlitas.csv")

TEST_MERET  = 60
SEQ_LEN     = 20
HIDDEN_SIZE = 64
NUM_LAYERS  = 2
EPOCHS      = 50
BATCH_SIZE  = 32
LR          = 0.001

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("14. MODELL ÖSSZEHASONLÍTÁS – BVB Elemzési Projekt")
print("=" * 60)


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)
elemzes = df[["bet_zaro", "eur_ron", "inflacio", "alapkamat"]].dropna().copy()

print(f"\n📥 Betöltve: {len(elemzes)} sor")

X_multi = elemzes[["eur_ron", "inflacio", "alapkamat"]].values
y_all   = elemzes["bet_zaro"].values

# Train/test split (ugyanaz mint a többi szkriptnél)
split    = len(elemzes) - TEST_MERET
X_train  = X_multi[:split]
X_test   = X_multi[split:]
y_train  = y_all[:split]
y_test   = y_all[split:]

eredmenyek = []


# ─────────────────────────────────────────────────────────────────────────────
# 3. LINEÁRIS REGRESSZIÓ (OLS)
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 1. Lineáris regresszió (OLS)...")

ols = LinearRegression()
ols.fit(X_train, y_train)
y_pred_ols = ols.predict(X_test)

rmse_ols = np.sqrt(mean_squared_error(y_test, y_pred_ols))
mae_ols  = mean_absolute_error(y_test, y_pred_ols)
mape_ols = np.mean(np.abs((y_test - y_pred_ols) / y_test)) * 100
r2_ols   = r2_score(y_all, ols.predict(X_multi))

eredmenyek.append({
    "Modell":         "Lineáris regresszió (OLS)",
    "R²":             round(r2_ols, 4),
    "RMSE":           round(rmse_ols, 2),
    "MAE":            round(mae_ols, 2),
    "MAPE (%)":       round(mape_ols, 2),
    "Paraméterek":    4,
    "Típus":          "Statisztikai",
    "Interpretálható": "Igen",
})
print(f"   RMSE={rmse_ols:.2f}  MAPE={mape_ols:.2f}%  R²={r2_ols:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. POLINOMIÁLIS REGRESSZIÓ (fok=2)
# ─────────────────────────────────────────────────────────────────────────────

print("📊 2. Polinomiális regresszió (fok=2)...")

poly2 = Pipeline([
    ("poly", PolynomialFeatures(degree=2, include_bias=False)),
    ("reg",  LinearRegression())
])
poly2.fit(X_train, y_train)
y_pred_p2 = poly2.predict(X_test)

rmse_p2 = np.sqrt(mean_squared_error(y_test, y_pred_p2))
mae_p2  = mean_absolute_error(y_test, y_pred_p2)
mape_p2 = np.mean(np.abs((y_test - y_pred_p2) / y_test)) * 100
r2_p2   = r2_score(y_all, poly2.predict(X_multi))

eredmenyek.append({
    "Modell":         "Polinomiális regresszió (fok=2)",
    "R²":             round(r2_p2, 4),
    "RMSE":           round(rmse_p2, 2),
    "MAE":            round(mae_p2, 2),
    "MAPE (%)":       round(mape_p2, 2),
    "Paraméterek":    10,
    "Típus":          "Statisztikai",
    "Interpretálható": "Részben",
})
print(f"   RMSE={rmse_p2:.2f}  MAPE={mape_p2:.2f}%  R²={r2_p2:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. POLINOMIÁLIS REGRESSZIÓ (fok=3)
# ─────────────────────────────────────────────────────────────────────────────

print("📊 3. Polinomiális regresszió (fok=3)...")

poly3 = Pipeline([
    ("poly", PolynomialFeatures(degree=3, include_bias=False)),
    ("reg",  LinearRegression())
])
poly3.fit(X_train, y_train)
y_pred_p3 = poly3.predict(X_test)

rmse_p3 = np.sqrt(mean_squared_error(y_test, y_pred_p3))
mae_p3  = mean_absolute_error(y_test, y_pred_p3)
mape_p3 = np.mean(np.abs((y_test - y_pred_p3) / y_test)) * 100
r2_p3   = r2_score(y_all, poly3.predict(X_multi))

eredmenyek.append({
    "Modell":         "Polinomiális regresszió (fok=3)",
    "R²":             round(r2_p3, 4),
    "RMSE":           round(rmse_p3, 2),
    "MAE":            round(mae_p3, 2),
    "MAPE (%)":       round(mape_p3, 2),
    "Paraméterek":    20,
    "Típus":          "Statisztikai",
    "Interpretálható": "Nehezen",
})
print(f"   RMSE={rmse_p3:.2f}  MAPE={mape_p3:.2f}%  R²={r2_p3:.4f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. ARIMA(2,1,0)
# ─────────────────────────────────────────────────────────────────────────────

print("📊 4. ARIMA(2,1,0)...")

bet_series  = elemzes["bet_zaro"].values
arima_train = bet_series[:split]
arima_test  = bet_series[split:]

arima_model = ARIMA(arima_train, order=(2, 1, 0)).fit()
y_pred_arima = arima_model.forecast(steps=TEST_MERET)

rmse_arima = np.sqrt(mean_squared_error(arima_test, y_pred_arima))
mae_arima  = mean_absolute_error(arima_test, y_pred_arima)
mape_arima = np.mean(np.abs((arima_test - y_pred_arima) / arima_test)) * 100

eredmenyek.append({
    "Modell":         "ARIMA(2,1,0)",
    "R²":             "–",
    "RMSE":           round(rmse_arima, 2),
    "MAE":            round(mae_arima, 2),
    "MAPE (%)":       round(mape_arima, 2),
    "Paraméterek":    3,
    "Típus":          "Idősor",
    "Interpretálható": "Igen",
})
print(f"   RMSE={rmse_arima:.2f}  MAPE={mape_arima:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 7. LSTM (újratanítás ugyanolyan beállításokkal)
# ─────────────────────────────────────────────────────────────────────────────

print("📊 5. LSTM (újratanítás)...")

features   = ["bet_zaro", "eur_ron", "inflacio", "alapkamat"]
adat       = elemzes[features].values
scaler     = MinMaxScaler()
adat_norm  = scaler.fit_transform(adat)
scaler_bet = MinMaxScaler()
scaler_bet.fit(elemzes[["bet_zaro"]])

def szekvencia(adat, seq_len):
    X, y = [], []
    for i in range(seq_len, len(adat)):
        X.append(adat[i - seq_len:i, :])
        y.append(adat[i, 0])
    return np.array(X), np.array(y)

X_seq, y_seq = szekvencia(adat_norm, SEQ_LEN)
split_seq    = len(X_seq) - TEST_MERET
X_tr, X_te   = X_seq[:split_seq], X_seq[split_seq:]
y_tr, y_te   = y_seq[:split_seq], y_seq[split_seq:]

X_tr_t = torch.FloatTensor(X_tr).to(device)
y_tr_t = torch.FloatTensor(y_tr).unsqueeze(1).to(device)
X_te_t = torch.FloatTensor(X_te).to(device)

class LSTMModell(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True,
                            dropout=0.2 if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden_size, 1)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

lstm_modell = LSTMModell(len(features), HIDDEN_SIZE, NUM_LAYERS).to(device)
optimizer   = torch.optim.Adam(lstm_modell.parameters(), lr=LR)
criterion   = nn.MSELoss()

from torch.utils.data import TensorDataset, DataLoader
ds     = TensorDataset(X_tr_t, y_tr_t)
loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

for epoch in range(EPOCHS):
    lstm_modell.train()
    for xb, yb in loader:
        optimizer.zero_grad()
        loss = criterion(lstm_modell(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(lstm_modell.parameters(), 1.0)
        optimizer.step()
    if (epoch + 1) % 10 == 0:
        print(f"   Epoch {epoch+1}/{EPOCHS}")

lstm_modell.eval()
with torch.no_grad():
    y_pred_lstm_norm = lstm_modell(X_te_t).cpu().numpy()

y_pred_lstm = scaler_bet.inverse_transform(y_pred_lstm_norm).flatten()
y_test_lstm = scaler_bet.inverse_transform(y_te.reshape(-1, 1)).flatten()

rmse_lstm = np.sqrt(mean_squared_error(y_test_lstm, y_pred_lstm))
mae_lstm  = mean_absolute_error(y_test_lstm, y_pred_lstm)
mape_lstm = np.mean(np.abs((y_test_lstm - y_pred_lstm) / y_test_lstm)) * 100

eredmenyek.append({
    "Modell":         "LSTM (2 réteg, 64 neuron)",
    "R²":             "–",
    "RMSE":           round(rmse_lstm, 2),
    "MAE":            round(mae_lstm, 2),
    "MAPE (%)":       round(mape_lstm, 2),
    "Paraméterek":    sum(p.numel() for p in lstm_modell.parameters()),
    "Típus":          "Neurális háló",
    "Interpretálható": "Nem",
})
print(f"   RMSE={rmse_lstm:.2f}  MAPE={mape_lstm:.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 8. ÖSSZESÍTŐ TÁBLÁZAT
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZESÍTŐ TÁBLÁZAT")
print("=" * 60)

eredm_df = pd.DataFrame(eredmenyek)
print(f"\n{eredm_df.to_string(index=False)}")

# Legjobb modellek
num_eredm = eredm_df[eredm_df["RMSE"] != "–"].copy()
legjobb_rmse = eredm_df.loc[eredm_df["RMSE"].astype(float).idxmin(), "Modell"]
legjobb_mape = eredm_df.loc[eredm_df["MAPE (%)"].astype(float).idxmin(), "Modell"]

print(f"\n   Legjobb RMSE alapján : {legjobb_rmse}")
print(f"   Legjobb MAPE alapján : {legjobb_mape}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

modellek_nev  = [e["Modell"] for e in eredmenyek]
rmse_ertekek  = [float(e["RMSE"]) for e in eredmenyek]
mape_ertekek  = [float(e["MAPE (%)"]) for e in eredmenyek]
tipus_szinek  = {
    "Statisztikai":  "tab:blue",
    "Idősor":        "tab:orange",
    "Neurális háló": "tab:red",
}
szinek = [tipus_szinek[e["Típus"]] for e in eredmenyek]

# --- 9a. RMSE összehasonlítás ---
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.barh(modellek_nev, rmse_ertekek, color=szinek, alpha=0.8, edgecolor="white")
ax.set_xlabel("RMSE (pont) – kisebb = jobb")
ax.set_title("Modellek összehasonlítása – RMSE (utolsó 60 nap)")
ax.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars, rmse_ertekek):
    ax.text(val + 10, bar.get_y() + bar.get_height()/2,
            f"{val:.0f}", va="center", fontsize=10)

from matplotlib.patches import Patch
legend_elem = [Patch(color=c, label=t) for t, c in tipus_szinek.items()]
ax.legend(handles=legend_elem, loc="lower right")
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "22_modell_rmse.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 9b. MAPE összehasonlítás ---
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.barh(modellek_nev, mape_ertekek, color=szinek, alpha=0.8, edgecolor="white")
ax.set_xlabel("MAPE (%) – kisebb = jobb")
ax.set_title("Modellek összehasonlítása – MAPE (utolsó 60 nap)")
ax.grid(True, alpha=0.3, axis="x")
for bar, val in zip(bars, mape_ertekek):
    ax.text(val + 0.05, bar.get_y() + bar.get_height()/2,
            f"{val:.2f}%", va="center", fontsize=10)
ax.legend(handles=legend_elem, loc="lower right")
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "23_modell_mape.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")

# --- 9c. Tényleges vs összes modell előrejelzése ---
test_datumok = df["datum"].iloc[split + len(elemzes) - len(df):
                                split + len(elemzes) - len(df) + TEST_MERET].values
test_datumok = pd.to_datetime(
    df["datum"].iloc[-TEST_MERET:].values
)

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(test_datumok, y_test, color="black",
        linewidth=2.0, label="Tényleges BET", zorder=5)
ax.plot(test_datumok, y_pred_ols,
        color="tab:blue", linewidth=1.2, linestyle="--",
        label=f"OLS (MAPE={mape_ols:.1f}%)", alpha=0.8)
ax.plot(test_datumok, y_pred_p2,
        color="tab:cyan", linewidth=1.2, linestyle="--",
        label=f"Poly(2) (MAPE={mape_p2:.1f}%)", alpha=0.8)
ax.plot(test_datumok, y_pred_arima,
        color="tab:orange", linewidth=1.2, linestyle="--",
        label=f"ARIMA (MAPE={mape_arima:.1f}%)", alpha=0.8)
ax.plot(test_datumok, y_pred_lstm,
        color="tab:red", linewidth=1.2, linestyle="--",
        label=f"LSTM (MAPE={mape_lstm:.1f}%)", alpha=0.8)
ax.set_title("Modellek összehasonlítása – Tényleges vs Becsült BET (utolsó 60 nap)")
ax.set_ylabel("BET záróérték (pont)")
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "24_osszes_modell_elorejelzes.png")
plt.savefig(ut, bbox_inches="tight")
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. MENTÉS
# ─────────────────────────────────────────────────────────────────────────────

eredm_df.to_csv(KIMENET, index=False, sep=";", decimal=",", encoding="utf-8-sig")
print(f"\n💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("VÉGSŐ ÖSSZEFOGLALÓ – Modell rangsor (MAPE alapján)")
print("=" * 60)

rangsor = sorted(eredmenyek, key=lambda x: float(x["MAPE (%)"]))
for i, e in enumerate(rangsor, 1):
    print(f"   {i}. {e['Modell']:<35} MAPE={e['MAPE (%)']:.2f}%  RMSE={e['RMSE']}")

print(f"""
Következtetések:
  → Az egyszerűbb modellek (OLS, ARIMA) jól teljesítenek
    rövid távú előrejelzésnél a BET indexen
  → A komplexebb modellek (LSTM) nem feltétlenül jobbak
    kis mintán, rövid betanítással
  → Ez összhangban van a hatékony piacok elméletével

✅ Minden elemzés kész! Következő lépés: 11_dashboard.py frissítése
""")