"""
6_adattisztitas.py
==================
BVB Elemzési Projekt – Adattisztítás és összekapcsolás

Feladatok:
  1. Mind a 4 tábla betöltése az MSSQL adatbázisból
  2. Összekapcsolás közös napi DataFrame-be
  3. Hiányzó értékek kezelése (hétvégék, ünnepnapok)
  4. Outlierek dokumentálása
  5. Tisztított adatok visszamentése CSV-be (elemzésekhez)

Szerver  : BENI-G513RC\\SQLEXPRESS
Adatbázis: bvb_elemzes
"""

import pyodbc
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# 1. ADATBÁZIS KAPCSOLAT
# ─────────────────────────────────────────────────────────────────────────────

SZERVER   = r"BENI-G513RC\SQLEXPRESS"
ADATBAZIS = "bvb_elemzes"

conn_str = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SZERVER};"
    f"DATABASE={ADATBAZIS};"
    f"Trusted_Connection=yes;"
)

print("=" * 60)
print("6. ADATTISZTÍTÁS – BVB Elemzési Projekt")
print("=" * 60)

conn = pyodbc.connect(conn_str)

# ─────────────────────────────────────────────────────────────────────────────
# 2. TÁBLÁK BETÖLTÉSE
# ─────────────────────────────────────────────────────────────────────────────

print("\n📥 Táblák betöltése...")

# BET index
bet = pd.read_sql(
    "SELECT datum, zaro, forgalom FROM bet_index ORDER BY datum",
    conn
)
bet["datum"] = pd.to_datetime(bet["datum"])
print(f"   bet_index  : {len(bet):>5} sor  ({bet['datum'].min().date()} → {bet['datum'].max().date()})")

# EUR/RON árfolyam
eur = pd.read_sql(
    "SELECT datum, arfolyam FROM eur_ron ORDER BY datum",
    conn
)
eur["datum"] = pd.to_datetime(eur["datum"])
print(f"   eur_ron    : {len(eur):>5} sor  ({eur['datum'].min().date()} → {eur['datum'].max().date()})")

# Infláció (havi adat)
inf = pd.read_sql(
    "SELECT ev, honap, ertek FROM inflacio ORDER BY ev, honap",
    conn
)
print(f"   inflacio   : {len(inf):>5} sor  ({inf['ev'].min()}-{inf['honap'].min():02d} → {inf['ev'].max()}-{inf['honap'].max():02d})")

# Alapkamat (napi adat)
alap = pd.read_sql(
    "SELECT datum, ertek AS alapkamat FROM alapkamat ORDER BY datum",
    conn
)
alap["datum"] = pd.to_datetime(alap["datum"])
print(f"   alapkamat  : {len(alap):>5} sor  ({alap['datum'].min().date()} → {alap['datum'].max().date()})")

conn.close()


# ─────────────────────────────────────────────────────────────────────────────
# 3. INFLÁCIÓS ADAT NAPIVÁ ALAKÍTÁSA
#    Az infláció havi adat → minden naphoz hozzárendeljük az adott hónap értékét
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔄 Infláció: havi → napi konverzió...")

inf["datum"] = pd.to_datetime(
    inf["ev"].astype(str) + "-" + inf["honap"].astype(str).str.zfill(2) + "-01"
)
inf = inf[["datum", "ertek"]].rename(columns={"ertek": "inflacio"})

# Teljes napi tartomány
minden_nap = pd.date_range(start="2015-01-01", end="2025-12-31", freq="D")
napi_inf = pd.DataFrame({"datum": minden_nap})
napi_inf = pd.merge_asof(napi_inf, inf.sort_values("datum"), on="datum", direction="backward")

print(f"   Napi inflációs adatsor: {len(napi_inf)} sor")


# ─────────────────────────────────────────────────────────────────────────────
# 4. ÖSSZEKAPCSOLÁS – közös DataFrame
#    Alap: BET index kereskedési napjai (ez a legszűkebb halmaz)
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔗 Táblák összekapcsolása...")

df = bet.copy()
df = df.rename(columns={"zaro": "bet_zaro", "forgalom": "bet_forgalom"})

# EUR/RON – left join dátumra
df = df.merge(eur.rename(columns={"arfolyam": "eur_ron"}), on="datum", how="left")

# Alapkamat – left join dátumra
df = df.merge(alap, on="datum", how="left")

# Infláció – merge_asof (legközelebbi korábbi havi érték)
df = pd.merge_asof(df.sort_values("datum"), napi_inf.sort_values("datum"), on="datum", direction="backward")

df = df.sort_values("datum").reset_index(drop=True)

print(f"   Összekapcsolt DataFrame: {len(df)} sor, {len(df.columns)} oszlop")
print(f"   Oszlopok: {list(df.columns)}")


# ─────────────────────────────────────────────────────────────────────────────
# 5. HIÁNYZÓ ÉRTÉKEK VIZSGÁLATA
# ─────────────────────────────────────────────────────────────────────────────

print("\n🔍 Hiányzó értékek (NaN):")
for col in df.columns:
    n = df[col].isna().sum()
    if n > 0:
        print(f"   {col:<15}: {n} hiányzó érték")
    else:
        print(f"   {col:<15}: ✅ teljes")

# EUR/RON hiányzó napok kezelése: forward-fill
# (ünnepnapok, hétvégék – az utolsó érvényes árfolyamot visszük tovább)
eur_hiany_elott = df["eur_ron"].isna().sum()
df["eur_ron"] = df["eur_ron"].ffill()
eur_hiany_utan = df["eur_ron"].isna().sum()
print(f"\n   EUR/RON forward-fill: {eur_hiany_elott} → {eur_hiany_utan} hiányzó érték")

# Alapkamat hiányzó napok (nem várható, de ellenőrizzük)
alap_hiany = df["alapkamat"].isna().sum()
if alap_hiany > 0:
    df["alapkamat"] = df["alapkamat"].ffill()
    print(f"   Alapkamat forward-fill: {alap_hiany} hiányzó érték javítva")

# Infláció hiányzó (nem várható)
inf_hiany = df["inflacio"].isna().sum()
if inf_hiany > 0:
    df["inflacio"] = df["inflacio"].ffill()
    print(f"   Infláció forward-fill: {inf_hiany} hiányzó érték javítva")


# ─────────────────────────────────────────────────────────────────────────────
# 6. LEVEZETETT OSZLOPOK
# ─────────────────────────────────────────────────────────────────────────────

print("\n➕ Levezetett oszlopok hozzáadása...")

# Napi hozam (%)
df["bet_hozam"] = df["bet_zaro"].pct_change() * 100

# Év, hónap (VAR modellhez hasznos)
df["ev"]    = df["datum"].dt.year
df["honap"] = df["datum"].dt.month

print(f"   bet_hozam : napi százalékos változás")
print(f"   ev, honap : időbeli bontás")


# ─────────────────────────────────────────────────────────────────────────────
# 7. OUTLIEREK DOKUMENTÁLÁSA
# ─────────────────────────────────────────────────────────────────────────────

print("\n⚠️  Outlierek azonosítása (|hozam| > 4%):")
print(f"   {'Dátum':<14} {'Hozam':>8}  {'BET záró':>10}  {'Megjegyzés'}")
print("   " + "-" * 65)

ismert_outlierek = {
    "2015-08-24": "Kínai tőzsdekrach",
    "2018-12-19": "Román adótörvény változás",
    "2020-03-16": "COVID-19 összeomlás",
    "2020-03-09": "COVID + olajárháború",
    "2022-02-24": "Orosz-ukrán háború kitörése",
}

outlierek = df[df["bet_hozam"].abs() > 4.0].copy()
for _, row in outlierek.iterrows():
    datum_str = str(row["datum"].date())
    megj = ismert_outlierek.get(datum_str, "– azonosítandó")
    print(f"   {datum_str:<14} {row['bet_hozam']:>7.2f}%  {row['bet_zaro']:>10.2f}  {megj}")

print(f"\n   Összesen: {len(outlierek)} outlier nap")
print(f"   → Megtartjuk és dokumentáljuk (nem töröljük)!")

# Outlier jelölő oszlop
df["outlier"] = df["bet_hozam"].abs() > 4.0


# ─────────────────────────────────────────────────────────────────────────────
# 8. VÉGSŐ ELLENŐRZÉS
# ─────────────────────────────────────────────────────────────────────────────

print("\n📊 Tisztított DataFrame összesítő:")
print(f"   Sorok      : {len(df)}")
print(f"   Időszak    : {df['datum'].min().date()} → {df['datum'].max().date()}")
print(f"   Oszlopok   : {list(df.columns)}")
print(f"\n   Leíró statisztika:")
print(df[["bet_zaro", "eur_ron", "inflacio", "alapkamat", "bet_hozam"]].describe().round(3).to_string())


# ─────────────────────────────────────────────────────────────────────────────
# 9. MENTÉS CSV-BE (elemzésekhez)
# ─────────────────────────────────────────────────────────────────────────────

KIMENET = r"D:\3. év\Államvizsga\BVB_Elemzes\tisztitott_adatok.csv"

df.to_csv(KIMENET, index=False, sep=";", decimal=",", encoding="utf-8-sig")
print(f"\n💾 Mentve: {KIMENET}")

print("\n" + "=" * 60)
print("✅ Adattisztítás kész!")
print("=" * 60)
print("""
Következő lépések:
  7_korrelacios_elemzes.py  – Pearson korreláció + hőtérkép
  8_regresszio.py           – Lineáris regresszió
  9_var_modell.py           – VAR modell (időbeli késés)
  10_arima.py               – ARIMA előrejelzés
""")