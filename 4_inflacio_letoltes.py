# ============================================
# 4_inflacio_letoltes.py
#
# Ez a fájl letölti a román inflációs adatokat
# az Eurostat hivatalos API-jából
# Mutató: HICP (Harmonised Index of Consumer Prices)
# Ez az EU szabványos inflációs mutatója
# ============================================

# requests = HTTP kérések küldéséhez
import requests

# pandas = adatkezeléshez
import pandas as pd

# pyodbc = MSSQL kapcsolathoz
import pyodbc

# ============================================
# ADATBÁZIS KAPCSOLAT
# ============================================

def kapcsolodas():
    conn = pyodbc.connect(
        r"DRIVER={ODBC Driver 17 for SQL Server};"
        r"SERVER=BENI-G513RC\SQLEXPRESS;"
        r"DATABASE=bvb_elemzes;"
        r"Trusted_Connection=yes;"
    )
    return conn

# ============================================
# INFLÁCIÓ LETÖLTÉS EUROSTAT-RÓL
# ============================================

def inflacio_letoltes():
    print("Román infláció letöltése...")
    print("Forrás: Eurostat API")
    print("Mutató: HICP (havi változás %)\n")

    # Eurostat API URL
    # prc_hicp_mmor = havi inflációs változás
    # geo=RO = Románia
    # coicop=CP00 = összes termék és szolgáltatás
    # sinceTimePeriod=2015-01 = 2015 januártól
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/"
        "statistics/1.0/data/prc_hicp_mmor"
        "?geo=RO"
        "&coicop=CP00"
        "&sinceTimePeriod=2015-01"
        "&format=JSON"
    )

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    # HTTP kérés
    print("Kapcsolódás az Eurostat API-hoz...")
    response = requests.get(url, headers=headers)

    if response.status_code != 200:
        print(f"❌ Hiba! HTTP státusz: {response.status_code}")
        return None

    # JSON feldolgozás
    # Az Eurostat JSON struktúrája:
    # {
    #   "dimension": {
    #     "time": {
    #       "category": {
    #         "index": {"2015-01": 0, "2015-02": 1, ...}
    #         "label": {"2015-01": "2015-01", ...}
    #       }
    #     }
    #   },
    #   "value": {0: 0.5, 1: 0.3, ...}
    # }
    data = response.json()

    # Időszakok kiszedése
    # Az index megmondja melyik időszak melyik pozíción van
    idoszakok = data["dimension"]["time"]["category"]["index"]

    # Értékek kiszedése
    # A value szótárban a kulcs a pozíció száma
    ertekek = data["value"]

    # Adatok összeállítása
    osszes_adat = []

    for idoszak, pozicio in idoszakok.items():
        # Csak akkor adjuk hozzá ha van érték
        # str(pozicio) mert a JSON kulcsok stringek
        if str(pozicio) in ertekek:
            # Időszak formátuma: "2015-01"
            # Szétbontjuk év és hónap részre
            ev = int(idoszak[:4])
            honap = int(idoszak[5:7])
            ertek = float(ertekek[str(pozicio)])

            osszes_adat.append({
                "ev": ev,
                "honap": honap,
                "ertek": ertek
            })

    # Lista → DataFrame
    df = pd.DataFrame(osszes_adat)

    # Rendezés év és hónap szerint
    df = df.sort_values(["ev", "honap"]).reset_index(drop=True)

    # Csak 2015-2025 közötti adatok
    df = df[df["ev"] <= 2025]

    print(f"✅ Letöltve: {len(df)} havi adat")
    print(f"   Első:   {df['ev'].min()}-{df['honap'].min():02d}")
    print(f"   Utolsó: {df['ev'].max()}-{df['honap'].max():02d}")
    print(f"   Min infláció: {df['ertek'].min():.2f}%")
    print(f"   Max infláció: {df['ertek'].max():.2f}%")

    # Kiírjuk a legmagasabb inflációs hónapokat
    print("\nTop 5 legmagasabb inflációs hónap:")
    top5 = df.nlargest(5, "ertek")
    for _, sor in top5.iterrows():
        print(f"   {int(sor['ev'])}-{int(sor['honap']):02d}: {sor['ertek']:.2f}%")

    return df

# ============================================
# ADATOK MENTÉSE ADATBÁZISBA
# ============================================

def adatok_mentese(df, conn):
    print("\nAdatok mentése az adatbázisba...")

    cursor = conn.cursor()
    mentett = 0
    kihagyott = 0

    for _, sor in df.iterrows():
        # Duplikáció ellenőrzés
        # Egy hónap csak egyszer szerepelhet
        cursor.execute(
            "SELECT COUNT(*) FROM inflacio WHERE ev = ? AND honap = ?",
            int(sor["ev"]), int(sor["honap"])
        )

        if cursor.fetchone()[0] == 0:
            cursor.execute("""
                INSERT INTO inflacio (ev, honap, ertek)
                VALUES (?, ?, ?)
            """,
                int(sor["ev"]),
                int(sor["honap"]),
                float(sor["ertek"])
            )
            mentett += 1
        else:
            kihagyott += 1

    conn.commit()
    print(f"✅ Mentve:    {mentett} új sor")
    print(f"   Kihagyva: {kihagyott} már létező sor")

# ============================================
# FŐ PROGRAM
# ============================================

if __name__ == "__main__":
    print("=== Román Infláció Letöltő ===\n")

    # Kapcsolódás
    print("Kapcsolódás az adatbázishoz...")
    conn = kapcsolodas()
    print("Kapcsolódás sikeres!\n")

    # Letöltés
    df = inflacio_letoltes()

    if df is not None:
        # Mentés
        adatok_mentese(df, conn)

    conn.close()
    print("\n=== Kész! ===")