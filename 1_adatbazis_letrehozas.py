# ============================================
# 1_adatbazis_letrehozas.py
#
# Ez a fájl létrehozza az adatbázis tábláit.
# Csak EGYSZER kell futtatni – az elején.
# ============================================

# pyodbc = Python könyvtár ami összeköti
# a Pythont az MSSQL adatbázissal
import pyodbc

# ============================================
# ADATBÁZIS KAPCSOLAT
# ============================================

def kapcsolodas():
    # pyodbc.connect() = kapcsolatot nyit az MSSQL-hez
    # Az r"..." előtag = raw string
    # → a visszaperjel nem escape karakter
    # → BENI-G513RC\SQLEXPRESS marad ahogy van
    conn = pyodbc.connect(
        # ODBC Driver = az a szoftver ami
        # a Python és az MSSQL között közvetít
        r"DRIVER={ODBC Driver 17 for SQL Server};"
        
        # SERVER = a szerver neve amit SSMS-ben láttál
        r"SERVER=BENI-G513RC\SQLEXPRESS;"
        
        # DATABASE = melyik adatbázishoz kapcsolódunk
        r"DATABASE=bvb_elemzes;"
        
        # Trusted_Connection = Windows Authentication
        # → nem kell felhasználónév és jelszó
        r"Trusted_Connection=yes;"
    )
    # Visszaadjuk a kapcsolat objektumot
    # hogy más függvények is használhassák
    return conn

# ============================================
# TÁBLÁK LÉTREHOZÁSA
# ============================================

def tablak_letrehozasa(conn):
    # cursor = olyan mint egy "toll"
    # amivel SQL parancsokat írunk az adatbázisba
    cursor = conn.cursor()
    
    # ── 1. TÁBLA: bet_index ──────────────────
    # Ez tárolja a BET index napi értékeit
    # IF NOT EXISTS = csak akkor hozza létre
    # ha még nem létezik → biztonságos újrafuttatáshoz
    cursor.execute("""
        IF NOT EXISTS (
            SELECT * FROM sysobjects 
            WHERE name='bet_index' AND xtype='U'
        )
        CREATE TABLE bet_index (
            -- id = egyedi azonosító
            -- IDENTITY = automatikusan növeli (1,2,3...)
            -- PRIMARY KEY = minden sor egyedi
            id      INT IDENTITY PRIMARY KEY,
            
            -- datum = kereskedési nap
            -- DATE típus = csak dátum, nem tartalmaz időt
            datum   DATE NOT NULL,
            
            -- nyito = reggeli nyitóár
            -- DECIMAL(10,2) = max 10 számjegy, 2 tizedes
            nyito   DECIMAL(10,2),
            
            -- max = aznapi legmagasabb ár
            max     DECIMAL(10,2),
            
            -- min = aznapi legalacsonyabb ár
            min     DECIMAL(10,2),
            
            -- zaro = záróár – ezt elemezzük főleg!
            zaro    DECIMAL(10,2),
            
            -- forgalom = hány részvény cserélt gazdát
            forgalom BIGINT
        )
    """)
    print("✅ bet_index tábla készen!")

    # ── 2. TÁBLA: eur_ron ────────────────────
    # Ez tárolja az EUR/RON napi árfolyamot
    # Az NBR (román jegybank) adatai alapján
    cursor.execute("""
        IF NOT EXISTS (
            SELECT * FROM sysobjects 
            WHERE name='eur_ron' AND xtype='U'
        )
        CREATE TABLE eur_ron (
            id      INT IDENTITY PRIMARY KEY,
            
            -- datum = az árfolyam napja
            datum   DATE NOT NULL,
            
            -- arfolyam = mennyi RON ér 1 EUR-t
            -- Pl: 4.97 → 1 EUR = 4.97 RON
            arfolyam DECIMAL(10,4)
        )
    """)
    print("✅ eur_ron tábla készen!")

    # ── 3. TÁBLA: inflaciо ───────────────────
    # Ez tárolja a román havi inflációs adatokat
    # Forrás: Eurostat
    cursor.execute("""
        IF NOT EXISTS (
            SELECT * FROM sysobjects 
            WHERE name='inflacio' AND xtype='U'
        )
        CREATE TABLE inflacio (
            id      INT IDENTITY PRIMARY KEY,
            
            -- ev = melyik év (pl: 2023)
            ev      INT NOT NULL,
            
            -- honap = melyik hónap (1-12)
            honap   INT NOT NULL,
            
            -- ertek = inflációs ráta százalékban
            -- Pl: 8.5 → 8.5% infláció
            ertek   DECIMAL(6,2)
        )
    """)
    print("✅ inflacio tábla készen!")

    # ── 4. TÁBLA: alapkamat ──────────────────
    # Ez tárolja az NBR alapkamat változásait
    # Az alapkamat ritkán változik – havonta/negyedévente
    cursor.execute("""
        IF NOT EXISTS (
            SELECT * FROM sysobjects 
            WHERE name='alapkamat' AND xtype='U'
        )
        CREATE TABLE alapkamat (
            id      INT IDENTITY PRIMARY KEY,
            
            -- datum = mikor lépett életbe az új kamat
            datum   DATE NOT NULL,
            
            -- ertek = kamatláb százalékban
            -- Pl: 7.0 → 7.0% alapkamat
            ertek   DECIMAL(5,2)
        )
    """)
    print("✅ alapkamat tábla készen!")

    # conn.commit() = véglegesíti a változtatásokat
    # olyan mint a "Mentés" gomb
    # commit nélkül az adatok elvesznek!
    conn.commit()
    print("\n✅ Minden tábla sikeresen létrehozva!")

# ============================================
# FŐ PROGRAM
# ============================================

# Ez a sor ellenőrzi hogy közvetlenül
# futtatjuk-e ezt a fájlt
# Ha igen → lefut a main()
# Ha más fájlból importáljuk → nem fut le
if __name__ == "__main__":
    print("=== Adatbázis létrehozása ===\n")
    
    # Kapcsolódás az adatbázishoz
    print("Kapcsolódás...")
    conn = kapcsolodas()
    print("Kapcsolódás sikeres!\n")
    
    # Táblák létrehozása
    print("Táblák létrehozása...")
    tablak_letrehozasa(conn)
    
    # Kapcsolat lezárása
    # Fontos! Mindig zárjuk le ha végeztünk
    conn.close()
    print("\n=== Kész! ===")