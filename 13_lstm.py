"""
13_lstm.py
==========
BVB Elemzési Projekt – LSTM előrejelzés (PyTorch)

Feladatok:
  1. Adatok előkészítése (normalizálás, szekvenciák)
  2. LSTM modell definiálása és tanítása
  3. Backtesting (utolsó 60 nap)
  4. 30 napos előrejelzés
  5. Összehasonlítás az ARIMA modellel
  6. Eredmények mentése + grafikonok

Bemenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
Kimenet : D:\\3. év\\Államvizsga\\BVB_Elemzes\\lstm_eredmenyek.txt
          D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
import os

matplotlib.use("Agg")

# Reprodukálhatóság
torch.manual_seed(42)
np.random.seed(42)

# ─────────────────────────────────────────────────────────────────────────────
# 1. BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")
KIMENET        = os.path.join(MUNKAKONYVTAR, "lstm_eredmenyek.txt")

# LSTM hiperparaméterek
SEQ_LEN     = 20      # hány múltbeli napot lát a modell
HIDDEN_SIZE = 64      # LSTM rejtett réteg mérete
NUM_LAYERS  = 2       # LSTM rétegek száma
EPOCHS      = 50      # tanítási körök
BATCH_SIZE  = 32      # batch méret
LR          = 0.001   # tanulási ráta
TEST_MERET  = 60      # backtesting: utolsó 60 nap
ELORE_NAP   = 30      # előrejelzés napok száma

os.makedirs(GRAFIKON_MAPPA, exist_ok=True)

plt.rcParams["figure.dpi"]     = 150
plt.rcParams["font.size"]      = 11
plt.rcParams["axes.titlesize"] = 13

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("13. LSTM ELŐREJELZÉS – BVB Elemzési Projekt")
print("=" * 60)
print(f"\n   Eszköz: {device}")
print(f"   SEQ_LEN={SEQ_LEN}, HIDDEN={HIDDEN_SIZE}, LAYERS={NUM_LAYERS}")
print(f"   EPOCHS={EPOCHS}, BATCH={BATCH_SIZE}, LR={LR}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. ADATOK BETÖLTÉSE ÉS ELŐKÉSZÍTÉSE
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
df = df.sort_values("datum").reset_index(drop=True)

# Bemeneti jellemzők: BET záró + makrogazdasági mutatók
features   = ["bet_zaro", "eur_ron", "inflacio", "alapkamat"]
target_col = "bet_zaro"

adat = df[features].dropna().values
datumok = df["datum"].iloc[df[features].dropna().index].values

print(f"\n📥 Betöltve: {len(adat)} sor, {len(features)} jellemző")

# Normalizálás [0, 1] tartományra
scaler = MinMaxScaler()
adat_norm = scaler.fit_transform(adat)

# Csak a BET záró skálere (visszaalakításhoz)
scaler_bet = MinMaxScaler()
scaler_bet.fit(df[[target_col]].dropna())


# ─────────────────────────────────────────────────────────────────────────────
# 3. SZEKVENCIÁK LÉTREHOZÁSA
#    X: [t-SEQ_LEN, ..., t-1] → y: [t]
# ─────────────────────────────────────────────────────────────────────────────

def szekvencia_keszites(adat, seq_len, target_idx=0):
    X, y = [], []
    for i in range(seq_len, len(adat)):
        X.append(adat[i - seq_len:i, :])
        y.append(adat[i, target_idx])
    return np.array(X), np.array(y)

X_all, y_all = szekvencia_keszites(adat_norm, SEQ_LEN)

# Train / Test split
split = len(X_all) - TEST_MERET
X_train, X_test = X_all[:split], X_all[split:]
y_train, y_test = y_all[:split], y_all[split:]

print(f"   Train: {len(X_train)} szekvencia")
print(f"   Test : {len(X_test)} szekvencia")

# PyTorch tensorok
X_train_t = torch.FloatTensor(X_train).to(device)
y_train_t = torch.FloatTensor(y_train).unsqueeze(1).to(device)
X_test_t  = torch.FloatTensor(X_test).to(device)
y_test_t  = torch.FloatTensor(y_test).unsqueeze(1).to(device)

train_ds     = TensorDataset(X_train_t, y_train_t)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)


# ─────────────────────────────────────────────────────────────────────────────
# 4. LSTM MODELL DEFINÍCIÓJA
# ─────────────────────────────────────────────────────────────────────────────

class LSTMModell(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, output_size=1):
        super(LSTMModell, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.2 if num_layers > 1 else 0.0
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out

modell = LSTMModell(
    input_size=len(features),
    hidden_size=HIDDEN_SIZE,
    num_layers=NUM_LAYERS
).to(device)

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(modell.parameters(), lr=LR)

print(f"\n   Modell paraméterek: {sum(p.numel() for p in modell.parameters()):,}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. TANÍTÁS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("LSTM TANÍTÁS")
print("=" * 60)

veszt_lista = []

for epoch in range(1, EPOCHS + 1):
    modell.train()
    epoch_loss = 0.0

    for X_batch, y_batch in train_loader:
        optimizer.zero_grad()
        y_pred = modell(X_batch)
        loss   = criterion(y_pred, y_batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(modell.parameters(), max_norm=1.0)
        optimizer.step()
        epoch_loss += loss.item()

    avg_loss = epoch_loss / len(train_loader)
    veszt_lista.append(avg_loss)

    if epoch % 10 == 0 or epoch == 1:
        print(f"   Epoch {epoch:>3}/{EPOCHS}  |  Loss: {avg_loss:.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# 6. BACKTESTING – Teszt halmaz előrejelzése
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"BACKTESTING – Utolsó {TEST_MERET} nap")
print("=" * 60)

modell.eval()
with torch.no_grad():
    y_pred_norm = modell(X_test_t).cpu().numpy()

# Visszaalakítás eredeti skálára
y_pred_orig = scaler_bet.inverse_transform(y_pred_norm)
y_test_orig = scaler_bet.inverse_transform(y_test.reshape(-1, 1))

rmse = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
mae  = mean_absolute_error(y_test_orig, y_pred_orig)
mape = np.mean(np.abs((y_test_orig - y_pred_orig) / y_test_orig)) * 100

print(f"\n   RMSE : {rmse:.2f} pont")
print(f"   MAE  : {mae:.2f} pont")
print(f"   MAPE : {mape:.2f}%")
print(f"\n   Átlagos BET a teszt időszakban: {y_test_orig.mean():.2f} pont")
print(f"   RMSE / Átlag = {rmse/y_test_orig.mean()*100:.2f}% (relatív hiba)")

# ARIMA összehasonlítás
print(f"\n   Összehasonlítás az ARIMA(2,1,0) modellel:")
print(f"   {'Modell':<12} {'RMSE':>10} {'MAPE':>10}")
print(f"   {'-'*34}")
print(f"   {'ARIMA':<12} {'1711.95':>10} {'6.35%':>10}")
print(f"   {'LSTM':<12} {rmse:>10.2f} {mape:>9.2f}%")


# ─────────────────────────────────────────────────────────────────────────────
# 7. 30 NAPOS ELŐREJELZÉS
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(f"ELŐREJELZÉS – Következő {ELORE_NAP} nap")
print("=" * 60)

modell.eval()
utolso_seq = adat_norm[-SEQ_LEN:].copy()
elorejelzesek = []

with torch.no_grad():
    for _ in range(ELORE_NAP):
        x_input = torch.FloatTensor(utolso_seq).unsqueeze(0).to(device)
        pred_norm = modell(x_input).cpu().numpy()[0, 0]
        elorejelzesek.append(pred_norm)
        # Következő lépés: eltoljuk a szekvenciát
        uj_sor = utolso_seq[-1].copy()
        uj_sor[0] = pred_norm  # BET frissítése
        utolso_seq = np.vstack([utolso_seq[1:], uj_sor])

# Visszaalakítás
elore_orig = scaler_bet.inverse_transform(
    np.array(elorejelzesek).reshape(-1, 1)
)

utolso_datum = pd.to_datetime(datumok[-1])
jovobeli_datumok = pd.date_range(
    start=utolso_datum + pd.Timedelta(days=1),
    periods=ELORE_NAP,
    freq="B"
)

print(f"\n   {'Dátum':<14} {'Becsült BET':>12}")
print("   " + "-" * 28)
for datum, ertek in zip(jovobeli_datumok, elore_orig.flatten()):
    print(f"   {str(datum.date()):<14} {ertek:>12.2f}")


# ─────────────────────────────────────────────────────────────────────────────
# 8. GRAFIKONOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Grafikonok generálása...")

# Teszt dátumok
test_datumok = pd.to_datetime(datumok[-(TEST_MERET):])

# --- 8a. Tanítási loss ---
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(range(1, EPOCHS + 1), veszt_lista, color="tab:blue", linewidth=2)
ax.set_title("LSTM tanítási loss (MSE) epochonként")
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "18_lstm_loss.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 8b. Backtesting grafikon ---
fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(test_datumok, y_test_orig.flatten(),
        color="tab:blue", linewidth=1.5, label="Tényleges BET")
ax.plot(test_datumok, y_pred_orig.flatten(),
        color="tab:red", linewidth=1.5, linestyle="--", label="LSTM előrejelzés")
ax.set_title(f"LSTM – Backtesting (utolsó {TEST_MERET} nap)\n"
             f"RMSE={rmse:.0f} pont  |  MAPE={mape:.2f}%")
ax.set_ylabel("BET záróérték (pont)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "19_lstm_backtest.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 8c. 30 napos előrejelzés ---
utolso_120 = pd.to_datetime(datumok[-120:])
bet_120    = scaler_bet.inverse_transform(adat_norm[-120:, 0].reshape(-1, 1)).flatten()

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(utolso_120, bet_120,
        color="tab:blue", linewidth=1.2, label="Tényleges BET")
ax.plot(jovobeli_datumok, elore_orig.flatten(),
        color="tab:red", linewidth=2.0, label="LSTM előrejelzés (30 nap)")
ax.axvline(pd.to_datetime(datumok[-1]), color="gray",
           linewidth=1.0, linestyle=":")
ax.set_title(f"LSTM – BET index előrejelzés (következő {ELORE_NAP} nap)")
ax.set_ylabel("BET záróérték (pont)")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "20_lstm_elorejelzes.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")

# --- 8d. ARIMA vs LSTM összehasonlítás ---
fig, ax = plt.subplots(figsize=(10, 4))
modellek  = ["ARIMA(2,1,0)", "LSTM"]
rmse_ert  = [1711.95, rmse]
mape_ert  = [6.35, mape]
x         = np.arange(2)
szelesseg = 0.35

bars1 = ax.bar(x - szelesseg/2, rmse_ert, szelesseg,
               label="RMSE (pont)", color="tab:blue", alpha=0.8)
ax2b  = ax.twinx()
bars2 = ax2b.bar(x + szelesseg/2, mape_ert, szelesseg,
                 label="MAPE (%)", color="tab:orange", alpha=0.8)

ax.set_xticks(x)
ax.set_xticklabels(modellek)
ax.set_ylabel("RMSE (pont)")
ax2b.set_ylabel("MAPE (%)")
ax.set_title("ARIMA vs LSTM – Előrejelzési pontosság összehasonlítása")

lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2b.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right")
ax.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
ut = os.path.join(GRAFIKON_MAPPA, "21_arima_vs_lstm.png")
plt.savefig(ut)
plt.close()
print(f"   ✅ {ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 9. MODELL MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

modell_ut = os.path.join(MUNKAKONYVTAR, "lstm_modell.pth")
torch.save(modell.state_dict(), modell_ut)
print(f"\n💾 Modell mentve: {modell_ut}")


# ─────────────────────────────────────────────────────────────────────────────
# 10. EREDMÉNYEK MENTÉSE
# ─────────────────────────────────────────────────────────────────────────────

with open(KIMENET, "w", encoding="utf-8") as f:
    f.write("LSTM ELŐREJELZÉS – BVB Elemzési Projekt\n")
    f.write("=" * 60 + "\n\n")
    f.write(f"Architektúra: LSTM({NUM_LAYERS} réteg, {HIDDEN_SIZE} hidden)\n")
    f.write(f"SEQ_LEN={SEQ_LEN}, EPOCHS={EPOCHS}, LR={LR}\n\n")
    f.write(f"BACKTESTING ({TEST_MERET} nap)\n")
    f.write(f"  RMSE : {rmse:.2f} pont\n")
    f.write(f"  MAE  : {mae:.2f} pont\n")
    f.write(f"  MAPE : {mape:.2f}%\n\n")
    f.write(f"ARIMA vs LSTM\n")
    f.write(f"  ARIMA RMSE: 1711.95  MAPE: 6.35%\n")
    f.write(f"  LSTM  RMSE: {rmse:.2f}  MAPE: {mape:.2f}%\n\n")
    f.write(f"ELŐREJELZÉS – következő {ELORE_NAP} nap\n")
    f.write("-" * 30 + "\n")
    for datum, ertek in zip(jovobeli_datumok, elore_orig.flatten()):
        f.write(f"{str(datum.date()):<14} {ertek:.2f}\n")

print(f"💾 Eredmények mentve: {KIMENET}")


# ─────────────────────────────────────────────────────────────────────────────
# 11. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("ÖSSZEFOGLALÓ")
print("=" * 60)
print(f"""
LSTM architektúra:
  Rétegek  : {NUM_LAYERS} LSTM réteg
  Hidden   : {HIDDEN_SIZE} neuron
  Szekvencia: {SEQ_LEN} nap
  Tanítás  : {EPOCHS} epoch

Backtesting ({TEST_MERET} nap):
  RMSE : {rmse:.2f} pont
  MAPE : {mape:.2f}%

ARIMA vs LSTM:
  ARIMA RMSE=1711.95  MAPE=6.35%
  LSTM  RMSE={rmse:.2f}  MAPE={mape:.2f}%
  → {'LSTM jobb' if rmse < 1711.95 else 'ARIMA jobb'} előrejelzési pontosság szempontjából

30 napos előrejelzés:
  Első nap : {elore_orig[0][0]:.2f} pont
  Utolsó   : {elore_orig[-1][0]:.2f} pont
  Trend    : {'📈 emelkedő' if elore_orig[-1][0] > elore_orig[0][0] else '📉 csökkenő'}

Következő lépés: 14_modell_osszehasonlitas.py
""")