"""
5_alapkamat_letoltes.py
=======================
BVB Elemzési Projekt – NBR Alapkamat letöltése és MSSQL betöltése

Az NBR (Banca Nationala a Romaniei) alapkamat (policy rate) adatai
nincsenek közvetlen gépi API-n elérhetők. Az adatok az NBR döntési
közleményeiből kerültek összegyűjtésre (2015–2025).

Forrás: https://www.bnr.ro/Monetary-Policy-Rate-1939.aspx
        https://tradingeconomics.com/romania/interest-rate

Szerver : BENI-G513RC\\SQLEXPRESS
Adatbázis: bvb_elemzes
Tábla    : alapkamat (datum, ertek)
"""

import pyodbc
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# 1. NBR alapkamat historikus adatsor (2015–2025)
#    Minden sor: (hatályba lépés dátuma, kamatláb %)
#    Forrás: NBR sajtóközlemények + TradingEconomics historikus adatok
# ─────────────────────────────────────────────────────────────────────────────

alapkamat_adatok = [
    # Dátum           Kamat (%)
    # --- 2015 ---
    ("2015-01-01",    2.75),   # 2014 szeptembertől érvényes szint folytatása
    ("2015-05-06",    1.75),   # NBR 75 bps csökkentés (május 2015)
    # --- 2016 ---
    ("2016-01-01",    1.75),   # Változatlan
    # --- 2017 ---
    ("2017-01-01",    1.75),   # Változatlan
    ("2017-11-08",    1.75),   # Változatlan (utolsó ülés novemberben)
    # --- 2018 ---
    ("2018-01-08",    2.00),   # +25 bps (január 2018)
    ("2018-02-08",    2.25),   # +25 bps (február 2018)
    ("2018-05-09",    2.50),   # +25 bps (május 2018)
    # --- 2019 ---
    ("2019-01-01",    2.50),   # Változatlan
    # --- 2020 ---
    ("2020-01-01",    2.50),   # Változatlan
    ("2020-03-20",    2.00),   # COVID: -50 bps (március 2020)
    ("2020-05-13",    1.75),   # COVID: -25 bps (május 2020)
    ("2020-08-05",    1.50),   # COVID: -25 bps (augusztus 2020)
    # --- 2021 ---
    ("2021-01-01",    1.25),   # -25 bps (január 2021)
    # --- 2022 ---
    ("2022-01-01",    1.75),   # +50 bps (január 2022) – emelési ciklus kezdete
    ("2022-02-09",    2.00),   # +25 bps
    ("2022-04-06",    2.50),   # +50 bps
    ("2022-05-11",    3.75),   # +125 bps (nagy emelés)
    ("2022-07-06",    4.75),   # +100 bps
    ("2022-08-10",    5.50),   # +75 bps
    ("2022-11-09",    6.75),   # +125 bps
    # --- 2023 ---
    ("2023-01-11",    7.00),   # +25 bps (január 2023)
    ("2023-02-08",    7.00),   # Változatlan – emelési ciklus vége
    # --- 2024 ---
    ("2024-01-01",    7.00),   # Változatlan
    ("2024-07-10",    6.75),   # -25 bps (július 2024) – csökkentési ciklus kezdete
    ("2024-08-07",    6.50),   # -25 bps (augusztus 2024)
    # --- 2025 ---
    ("2025-01-01",    6.50),   # Változatlan
    ("2025-12-31",    6.50),   # Záró érték
]

# DataFrame létrehozása
df = pd.DataFrame(alapkamat_adatok, columns=["datum", "ertek"])
df["datum"] = pd.to_datetime(df["datum"])
df = df.sort_values("datum").reset_index(drop=True)

print("=" * 55)
print("NBR ALAPKAMAT – Historikus adatok (2015–2025)")
print("=" * 55)
print(df.to_string(index=False))
print(f"\nÖsszesen: {len(df)} kamatdöntési rekord")


# ─────────────────────────────────────────────────────────────────────────────
# 2. NAPI ADATSOR generálása (forward-fill módszer)
# ─────────────────────────────────────────────────────────────────────────────

minden_nap = pd.date_range(start="2015-01-01", end="2025-12-31", freq="D")
napi_df = pd.DataFrame({"datum": minden_nap})

df_sorted = df.sort_values("datum")
napi_df = pd.merge_asof(napi_df, df_sorted, on="datum", direction="backward")

print(f"\nNapi adatsor: {len(napi_df)} sor")
print(napi_df.head(10).to_string(index=False))
print("...")
print(napi_df.tail(5).to_string(index=False))


# ─────────────────────────────────────────────────────────────────────────────
# 3. MSSQL betöltés
# ─────────────────────────────────────────────────────────────────────────────

SZERVER   = r"BENI-G513RC\SQLEXPRESS"
ADATBAZIS = "bvb_elemzes"

conn_str = (
    f"DRIVER={{ODBC Driver 17 for SQL Server}};"
    f"SERVER={SZERVER};"
    f"DATABASE={ADATBAZIS};"
    f"Trusted_Connection=yes;"
)

print("\n" + "=" * 55)
print("MSSQL BETÖLTÉS")
print("=" * 55)

try:
    conn = pyodbc.connect(conn_str)
    cursor = conn.cursor()

    # Tábla ürítése újratöltés előtt
    cursor.execute("TRUNCATE TABLE alapkamat")
    conn.commit()
    print("✅ Tábla ürítve (TRUNCATE TABLE alapkamat)")

    # Batch INSERT – napi adatsor
    rows_inserted = 0
    batch = []
    for _, row in napi_df.iterrows():
        batch.append((row["datum"].date(), float(row["ertek"])))
        if len(batch) >= 500:
            cursor.executemany(
                "INSERT INTO alapkamat (datum, ertek) VALUES (?, ?)", batch
            )
            rows_inserted += len(batch)
            batch = []
    if batch:
        cursor.executemany(
            "INSERT INTO alapkamat (datum, ertek) VALUES (?, ?)", batch
        )
        rows_inserted += len(batch)

    conn.commit()
    print(f"✅ Sikeresen betöltve: {rows_inserted} sor")

    # Ellenőrző lekérdezés – összesítő
    cursor.execute("""
        SELECT
            MIN(datum)  AS elso_datum,
            MAX(datum)  AS utolso_datum,
            COUNT(*)    AS sorok,
            MIN(ertek)  AS min_kamat,
            MAX(ertek)  AS max_kamat,
            AVG(ertek)  AS atlag_kamat
        FROM alapkamat
    """)
    row = cursor.fetchone()
    print("\n📊 Adatbázis összesítő:")
    print(f"   Első dátum  : {row.elso_datum}")
    print(f"   Utolsó dátum: {row.utolso_datum}")
    print(f"   Sorok száma : {row.sorok}")
    print(f"   Min. kamat  : {row.min_kamat:.2f}%")
    print(f"   Max. kamat  : {row.max_kamat:.2f}%")
    print(f"   Átlag kamat : {row.atlag_kamat:.2f}%")

    # Ellenőrző lekérdezés – kamatváltások (LAG javítva CTE-be)
    cursor.execute("""
        WITH valtozasok AS (
            SELECT datum, ertek,
                   LAG(ertek) OVER (ORDER BY datum) AS elozo
            FROM alapkamat
        )
        SELECT datum, ertek
        FROM valtozasok
        WHERE ertek <> elozo OR elozo IS NULL
        ORDER BY datum
    """)
    print("\n📋 Kamatváltások idősorozata:")
    print(f"   {'Dátum':<14} {'Kamat':>8}")
    print("   " + "-" * 24)
    for r in cursor.fetchall():
        print(f"   {str(r.datum):<14} {r.ertek:>7.2f}%")

    cursor.close()
    conn.close()
    print("\n✅ Kapcsolat lezárva.")

except pyodbc.Error as e:
    print(f"\n❌ Adatbázis hiba: {e}")
    print("\nLehetséges okok:")
    print("  - Az ODBC Driver 17 nincs telepítve")
    print("  - A szerver neve/példány neve eltér")
    print("  - Az alapkamat tábla nem létezik (futtasd előbb: 1_adatbazis_letrehozas.py)")
    raise


# ─────────────────────────────────────────────────────────────────────────────
# 4. ÖSSZEFOGLALÓ
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 55)
print("ÖSSZEFOGLALÓ – Kamatpolitika 2015–2025")
print("=" * 55)
print("""
Kamatciklus áttekintése:
  2015 máj.  : 2.75% → 1.75%  (lazítás, alacsony infláció)
  2015–2017  : 1.75%           (historikus mélypont)
  2018 jan–máj: 1.75% → 2.50% (szigorítás, infláció emelkedik)
  2020 márc–aug: 2.50% → 1.50% (COVID-lazítás)
  2021 jan.  : 1.50% → 1.25%  (további lazítás)
  2022 jan–nov: 1.75% → 6.75% (agresszív szigorítás, infláció ↑↑)
  2023 jan.  : 7.00%           (csúcs – 18 éves rekord)
  2023–2024  : 7.00%           (tartós szünet)
  2024 júl–aug: 7.00% → 6.50% (óvatos csökkentés)
  2025       : 6.50%           (szünet – infláció még magas ~9-10%)

Következő lépés: 6_adattisztitas.py
""")