"""
11_dashboard.py
===============
BVB Elemzési Projekt – Streamlit interaktív dashboard (frissített)

Futtatás:
  streamlit run 11_dashboard.py

Bemenet:
  D:\\3. év\\Államvizsga\\BVB_Elemzes\\tisztitott_adatok.csv
  D:\\3. év\\Államvizsga\\BVB_Elemzes\\korrelacio_eredmenyek.csv
  D:\\3. év\\Államvizsga\\BVB_Elemzes\\modell_osszehasonlitas.csv
  D:\\3. év\\Államvizsga\\BVB_Elemzes\\grafikonok\\
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os

# ─────────────────────────────────────────────────────────────────────────────
# OLDAL BEÁLLÍTÁSOK
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="BVB Elemzési Dashboard",
    page_icon="📈",
    layout="wide"
)

MUNKAKONYVTAR  = r"D:\3. év\Államvizsga\BVB_Elemzes"
BEMENET        = os.path.join(MUNKAKONYVTAR, "tisztitott_adatok.csv")
KORR_BEMENET   = os.path.join(MUNKAKONYVTAR, "korrelacio_eredmenyek.csv")
MODELL_BEMENET = os.path.join(MUNKAKONYVTAR, "modell_osszehasonlitas.csv")
GRAFIKON_MAPPA = os.path.join(MUNKAKONYVTAR, "grafikonok")


# ─────────────────────────────────────────────────────────────────────────────
# ADATOK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_data
def betolt_adatok():
    df = pd.read_csv(BEMENET, sep=";", decimal=",", parse_dates=["datum"])
    return df.sort_values("datum").reset_index(drop=True)

@st.cache_data
def betolt_korrelacio():
    return pd.read_csv(KORR_BEMENET, sep=";", decimal=",")

@st.cache_data
def betolt_modellek():
    return pd.read_csv(MODELL_BEMENET, sep=";", decimal=",")

df    = betolt_adatok()
korr  = betolt_korrelacio()
modellek = betolt_modellek()


# ─────────────────────────────────────────────────────────────────────────────
# FEJLÉC
# ─────────────────────────────────────────────────────────────────────────────

st.title("📈 BET Index Elemzési Dashboard")
st.markdown(
    "**Makrogazdasági mutatók hatása a román tőzsdeindex (BET) mozgására – 2015–2025**"
)
st.markdown("---")


# ─────────────────────────────────────────────────────────────────────────────
# OLDALSÁV – SZŰRŐK
# ─────────────────────────────────────────────────────────────────────────────

st.sidebar.header("⚙️ Beállítások")

ev_min = int(df["datum"].dt.year.min())
ev_max = int(df["datum"].dt.year.max())

ev_tol, ev_ig = st.sidebar.slider(
    "Időszak",
    min_value=ev_min,
    max_value=ev_max,
    value=(ev_min, ev_max)
)

mutatok = st.sidebar.multiselect(
    "Megjelenített mutatók",
    options=["EUR/RON", "Infláció", "Alapkamat"],
    default=["EUR/RON", "Infláció", "Alapkamat"]
)

outlier_jeloles = st.sidebar.checkbox("Outlierek jelölése", value=True)

maszk = (df["datum"].dt.year >= ev_tol) & (df["datum"].dt.year <= ev_ig)
df_sz = df[maszk].copy()

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Szűrt sorok:** {len(df_sz):,}")
st.sidebar.markdown(f"**Időszak:** {ev_tol} – {ev_ig}")


# ─────────────────────────────────────────────────────────────────────────────
# NAVIGÁCIÓ – FÜLEK
# ─────────────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Összesítő",
    "📉 Idősorok",
    "🔗 Korreláció",
    "🤖 Modellek",
    "⚠️ Outlierek",
    "🖼️ Grafikonok"
])


# ─────────────────────────────────────────────────────────────────────────────
# 1. FÜLET: ÖSSZESÍTŐ
# ─────────────────────────────────────────────────────────────────────────────

with tab1:
    st.subheader("📊 Összesítő mutatók")

    k1, k2, k3, k4, k5 = st.columns(5)

    bet_valtozas = ((df_sz["bet_zaro"].iloc[-1] / df_sz["bet_zaro"].iloc[0]) - 1) * 100
    eur_valtozas = ((df_sz["eur_ron"].iloc[-1] / df_sz["eur_ron"].iloc[0]) - 1) * 100

    k1.metric("BET záró (utolsó)",
              f"{df_sz['bet_zaro'].iloc[-1]:,.0f} pt",
              f"{df_sz['bet_hozam'].iloc[-1]:+.2f}%")
    k2.metric("BET változás (időszak)",
              f"{bet_valtozas:+.1f}%",
              f"{df_sz['bet_zaro'].min():,.0f} – {df_sz['bet_zaro'].max():,.0f}")
    k3.metric("EUR/RON (utolsó)",
              f"{df_sz['eur_ron'].iloc[-1]:.4f}",
              f"{eur_valtozas:+.1f}%")
    k4.metric("Átlag infláció",
              f"{df_sz['inflacio'].mean():.2f}%",
              f"Min: {df_sz['inflacio'].min():.1f}%  Max: {df_sz['inflacio'].max():.1f}%")
    k5.metric("Alapkamat (utolsó)",
              f"{df_sz['alapkamat'].iloc[-1]:.2f}%",
              f"Átlag: {df_sz['alapkamat'].mean():.2f}%")

    st.markdown("---")
    st.subheader("📋 Leíró statisztika")
    st.dataframe(
        df_sz[["bet_zaro", "eur_ron", "inflacio", "alapkamat", "bet_hozam"]]
        .describe().round(3),
        use_container_width=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# 2. FÜLET: IDŐSOROK
# ─────────────────────────────────────────────────────────────────────────────

with tab2:
    st.subheader("📉 Idősorok")

    oszlop_map = {
        "EUR/RON":   ("eur_ron",   "tab:orange"),
        "Infláció":  ("inflacio",  "tab:green"),
        "Alapkamat": ("alapkamat", "tab:red"),
    }

    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax1.plot(df_sz["datum"], df_sz["bet_zaro"],
             color="tab:blue", linewidth=1.2, label="BET záró")

    if outlier_jeloles:
        out = df_sz[df_sz["outlier"] == True]
        ax1.scatter(out["datum"], out["bet_zaro"],
                    color="red", s=25, zorder=5, label="Outlier nap")

    ax1.set_ylabel("BET záróérték (pont)", color="tab:blue")
    ax1.set_xlabel("Dátum")

    if mutatok:
        ax2 = ax1.twinx()
        for mut in mutatok:
            oszlop, szin = oszlop_map[mut]
            ax2.plot(df_sz["datum"], df_sz[oszlop],
                     color=szin, linewidth=0.9, alpha=0.75, label=mut)
        ax2.set_ylabel("Makrogazdasági mutatók")
        lines2, labels2 = ax2.get_legend_handles_labels()
    else:
        lines2, labels2 = [], []

    lines1, labels1 = ax1.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown("---")
    st.subheader("📊 Éves volatilitás")
    col1, col2 = st.columns(2)

    with col1:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        hozamok = df_sz["bet_hozam"].dropna()
        ax2.hist(hozamok, bins=80, color="tab:blue", alpha=0.7, edgecolor="white")
        ax2.axvline(hozamok.mean(), color="red", linewidth=1.5,
                    linestyle="--", label=f"Átlag: {hozamok.mean():.3f}%")
        ax2.set_title("Napi hozamok eloszlása")
        ax2.set_xlabel("Napi hozam (%)")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    with col2:
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        ev_vol = df_sz.groupby("ev")["bet_hozam"].std()
        ax3.bar(ev_vol.index, ev_vol.values,
                color="tab:purple", alpha=0.7, edgecolor="white")
        ax3.set_title("Éves volatilitás (napi hozam szórása)")
        ax3.set_xlabel("Év")
        ax3.set_ylabel("Szórás (%)")
        ax3.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close()


# ─────────────────────────────────────────────────────────────────────────────
# 3. FÜLET: KORRELÁCIÓ
# ─────────────────────────────────────────────────────────────────────────────

with tab3:
    st.subheader("🔗 Korrelációs elemzés")

    col1, col2 = st.columns([1, 2])

    with col1:
        st.markdown("**Korrelációs mátrix**")
        korr_matrix = df_sz[["bet_zaro", "eur_ron", "inflacio", "alapkamat"]].corr()
        korr_matrix.index   = ["BET", "EUR/RON", "Infláció", "Alapkamat"]
        korr_matrix.columns = ["BET", "EUR/RON", "Infláció", "Alapkamat"]
        fig4, ax4 = plt.subplots(figsize=(5, 4))
        sns.heatmap(korr_matrix, annot=True, fmt=".3f",
                    cmap="RdYlGn", center=0, vmin=-1, vmax=1,
                    square=True, linewidths=0.5, ax=ax4)
        plt.tight_layout()
        st.pyplot(fig4)
        plt.close()

    with col2:
        st.markdown("**Pearson korrelációs eredmények**")
        st.dataframe(
            korr.style.format({"r": "{:.4f}", "p_ertek": "{:.6f}"}),
            use_container_width=True
        )


# ─────────────────────────────────────────────────────────────────────────────
# 4. FÜLET: MODELLEK
# ─────────────────────────────────────────────────────────────────────────────

with tab4:
    st.subheader("🤖 Modell összehasonlítás")

    st.markdown("**Összesítő táblázat**")
    st.dataframe(
        modellek.style.format({
            "RMSE":     "{:.2f}",
            "MAE":      "{:.2f}",
            "MAPE (%)": "{:.2f}",
        }).background_gradient(subset=["RMSE", "MAPE (%)"], cmap="RdYlGn_r"),
        use_container_width=True
    )

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        kep_ut = os.path.join(GRAFIKON_MAPPA, "22_modell_rmse.png")
        if os.path.exists(kep_ut):
            st.image(kep_ut, caption="RMSE összehasonlítás", use_container_width=True)

    with col2:
        kep_ut = os.path.join(GRAFIKON_MAPPA, "23_modell_mape.png")
        if os.path.exists(kep_ut):
            st.image(kep_ut, caption="MAPE összehasonlítás", use_container_width=True)

    st.markdown("---")
    kep_ut = os.path.join(GRAFIKON_MAPPA, "24_osszes_modell_elorejelzes.png")
    if os.path.exists(kep_ut):
        st.image(kep_ut, caption="Összes modell előrejelzése", use_container_width=True)

    st.markdown("---")
    st.subheader("📈 ARIMA vs LSTM")
    col3, col4 = st.columns(2)
    with col3:
        kep_ut = os.path.join(GRAFIKON_MAPPA, "12_arima_backtest.png")
        if os.path.exists(kep_ut):
            st.image(kep_ut, caption="ARIMA backtesting", use_container_width=True)
    with col4:
        kep_ut = os.path.join(GRAFIKON_MAPPA, "19_lstm_backtest.png")
        if os.path.exists(kep_ut):
            st.image(kep_ut, caption="LSTM backtesting", use_container_width=True)


# ─────────────────────────────────────────────────────────────────────────────
# 5. FÜLET: OUTLIEREK
# ─────────────────────────────────────────────────────────────────────────────

with tab5:
    st.subheader("⚠️ Outlier napok (|hozam| > 4%)")

    outlier_df = df_sz[df_sz["outlier"] == True][
        ["datum", "bet_zaro", "bet_hozam", "eur_ron", "inflacio", "alapkamat"]
    ].copy()
    outlier_df["datum"] = outlier_df["datum"].dt.date
    outlier_df = outlier_df.sort_values("bet_hozam")
    outlier_df.columns = ["Dátum", "BET záró", "Hozam (%)",
                           "EUR/RON", "Infláció", "Alapkamat"]

    st.dataframe(
        outlier_df.style.format({
            "BET záró":  "{:,.2f}",
            "Hozam (%)": "{:+.2f}%",
            "EUR/RON":   "{:.4f}",
            "Infláció":  "{:.2f}",
            "Alapkamat": "{:.2f}",
        }).background_gradient(subset=["Hozam (%)"], cmap="RdYlGn"),
        use_container_width=True
    )


# ─────────────────────────────────────────────────────────────────────────────
# 6. FÜLET: GRAFIKONOK GALÉRIA
# ─────────────────────────────────────────────────────────────────────────────

with tab6:
    st.subheader("🖼️ Elemzési grafikonok galéria")

    grafikon_fajlok = {
        "Korrelációs mátrix":             "01_korrelacious_matrix.png",
        "Szórásdiagramok":                "02_scatter_plots.png",
        "Lag korreláció":                 "03_lag_korrelacio.png",
        "BET + EUR/RON idősor":           "04_idosor_bet_eurron.png",
        "Egyszerű regressziók":           "05_egyszerу_regressziok.png",
        "OLS: tényleges vs becsült":      "06_ols_tenyleges_becsult.png",
        "OLS residuálok":                 "07_residualok.png",
        "Beta együtthatók":               "08_beta_egytthatuk.png",
        "Variancia dekompozíció (VAR)":   "10_variancia_dekompozicio.png",
        "ACF / PACF":                     "11_acf_pacf.png",
        "ARIMA backtesting":              "12_arima_backtest.png",
        "ARIMA előrejelzés (30 nap)":     "13_arima_elorejelzes.png",
        "ARIMA diagnosztika":             "14_arima_diagnostika.png",
        "Polinomiális regressziók":       "15_polinomialis_egyszerу.png",
        "Polinomiális többváltozós":      "16_polinomialis_tobbvaltozos.png",
        "R² összehasonlítás":             "17_r2_összehasonlitas.png",
        "LSTM tanítási loss":             "18_lstm_loss.png",
        "LSTM backtesting":               "19_lstm_backtest.png",
        "LSTM előrejelzés (30 nap)":      "20_lstm_elorejelzes.png",
        "ARIMA vs LSTM":                  "21_arima_vs_lstm.png",
        "Modell RMSE összehasonlítás":    "22_modell_rmse.png",
        "Modell MAPE összehasonlítás":    "23_modell_mape.png",
        "Összes modell előrejelzése":     "24_osszes_modell_elorejelzes.png",
    }

    kivalasztott = st.selectbox(
        "Válassz grafikont:",
        options=list(grafikon_fajlok.keys())
    )

    grafikon_ut = os.path.join(GRAFIKON_MAPPA, grafikon_fajlok[kivalasztott])
    if os.path.exists(grafikon_ut):
        st.image(grafikon_ut, use_container_width=True)
    else:
        st.warning(f"A grafikon még nem létezik: {grafikon_fajlok[kivalasztott]}")


# ─────────────────────────────────────────────────────────────────────────────
# NYERS ADATOK
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
with st.expander("📋 Nyers adatok megtekintése"):
    st.dataframe(
        df_sz[["datum", "bet_zaro", "bet_hozam", "eur_ron",
               "inflacio", "alapkamat", "outlier"]].style.format({
            "bet_zaro":  "{:,.2f}",
            "bet_hozam": "{:+.3f}%",
            "eur_ron":   "{:.4f}",
            "inflacio":  "{:.2f}",
            "alapkamat": "{:.2f}",
        }),
        use_container_width=True,
        height=400
    )
    csv = df_sz.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
    st.download_button(
        label="⬇️ Letöltés CSV-ben",
        data=csv,
        file_name="bet_szurt_adatok.csv",
        mime="text/csv"
    )

st.markdown("---")
st.caption("BVB Elemzési Projekt – Szakdolgozat | "
           "Adatforrások: Stooq.com, NBR API, Eurostat API")