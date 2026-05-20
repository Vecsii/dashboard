# ============================================
# 2_bet_index_letoltes.py
#
# Ez a fájl beolvassa a Stooq-ról letöltött
# BET index CSV fájlt és elmenti az MSSQL-be
# ============================================

import pandas as pd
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
# CSV BEOLVASÁS
# ============================================

def bet_index_betoltes():
    print("BET index CSV beolvasása...")
    
    # read_csv() = CSV fájl beolvasása DataFrame-be
    # A fájl a helyi gépünkön van
    df = pd.read_csv(
        "D:/3. év/Államvizsga/BVB_Elemzes/bet_index.csv"
    )
    
    # Oszlopok átnevezése kisbetűsre
    # Az eredeti: Date, Open, High, Low, Close, Volume
    # Utána:      datum, nyito, max, min, zaro, forgalom
    df.columns = ["datum", "nyito", "max", "min", "zaro", "forgalom"]
    
    # Dátum oszlop átalakítása dátum típusra
    # Az eredeti szöveg: "2015-01-02"
    # Utána: Python dátum objektum
    df["datum"] = pd.to_datetime(df["datum"]).dt.date
    
    # Szűrés 2015-2025 közötti időszakra
    # Ez a mi vizsgált időszakunk
    from datetime import date
    df = df[
        (df["datum"] >= date(2015, 1, 1)) &
        (df["datum"] <= date(2025, 12, 31))
    ]
    
    # Hiányzó értékek eltávolítása
    # Az utolsó sorban Volume = NaN volt
    df = df.dropna()
    
    # Rendezés dátum szerint – legrégibb először
    df = df.sort_values("datum").reset_index(drop=True)
    
    print(f"✅ Beolvasva: {len(df)} kereskedési nap")
    print(f"   Első nap:   {df['datum'].min()}")
    print(f"   Utolsó nap: {df['datum'].max()}")
    print(f"   Min záróár: {df['zaro'].min():.2f}")
    print(f"   Max záróár: {df['zaro'].max():.2f}")
    
    return df

# ============================================
# OUTLIER SZŰRÉS
# ============================================

def outlier_szures(df):
    print("\nOutlier szűrés...")
    
    # Napi változás kiszámítása százalékban
    # pct_change() = előző naphoz képesti változás
    # *100 = százalékba konvertálás
    df["napi_valtozas"] = df["zaro"].pct_change() * 100
    
    # IQR módszer – outlier határok
    Q1 = df["napi_valtozas"].quantile(0.25)
    Q3 = df["napi_valtozas"].quantile(0.75)
    IQR = Q3 - Q1
    
    # 3×IQR határok
    # Tőzsdén nagyobb ingadozás is normális
    # ezért 3×IQR-t használunk 1.5× helyett
    also_hatar = Q1 - 3 * IQR
    felso_hatar = Q3 + 3 * IQR
    
    print(f"   Alsó határ:  {also_hatar:.2f}%")
    print(f"   Felső határ: {felso_hatar:.2f}%")
    
    # Outlierek megjelölése
    # True = outlier, False = normális
    df["outlier"] = (
        (df["napi_valtozas"] < also_hatar) |
        (df["napi_valtozas"] > felso_hatar)
    )
    
    # Outlierek kiírása
    outlierek = df[df["outlier"] == True]
    print(f"\n   Talált outlierek: {len(outlierek)} nap")
    
    if len(outlierek) > 0:
        print(outlierek[["datum", "zaro", "napi_valtozas"]].to_string())
    
    print("\n⚠️  Outliereket megtartjuk – dokumentáljuk a dolgozatban!")
    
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
        cursor.execute(
            "SELECT COUNT(*) FROM bet_index WHERE datum = ?",
            sor["datum"]
        )
        
        if cursor.fetchone()[0] == 0:
            cursor.execute("""
                INSERT INTO bet_index
                (datum, nyito, max, min, zaro, forgalom)
                VALUES (?, ?, ?, ?, ?, ?)
            """,
                sor["datum"],
                float(sor["nyito"]),
                float(sor["max"]),
                float(sor["min"]),
                float(sor["zaro"]),
                int(sor["forgalom"])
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
    print("=== BET Index Betöltő ===\n")
    
    # Kapcsolódás
    print("Kapcsolódás az adatbázishoz...")
    conn = kapcsolodas()
    print("Kapcsolódás sikeres!\n")
    
    # CSV beolvasás
    df = bet_index_betoltes()
    
    # Outlier szűrés
    df = outlier_szures(df)
    
    # Mentés adatbázisba
    adatok_mentese(df, conn)
    
    conn.close()
    print("\n=== Kész! ===")