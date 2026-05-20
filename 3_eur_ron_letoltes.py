# ============================================
# 3_eur_ron_letoltes.py
#
# Ez a fájl letölti az EUR/RON árfolyamot
# a román jegybank (NBR) hivatalos adataiból
# Forrás: www.bnr.ro (Banca Nationala a Romaniei)
# ============================================

# requests = HTTP kérések küldéséhez
import requests

# pandas = adatkezeléshez
import pandas as pd

# pyodbc = MSSQL kapcsolathoz
import pyodbc

# xml.etree = XML fájlok feldolgozásához
# Az NBR XML formátumban adja az adatokat
import xml.etree.ElementTree as ET

# datetime = dátumokkal való munkához
from datetime import date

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
# EUR/RON LETÖLTÉS AZ NBR-RŐL
# ============================================

def eur_ron_letoltes():
    print("EUR/RON árfolyam letöltése...")
    print("Forrás: NBR (Banca Nationala a Romaniei)")
    print("Időszak: 2015-2025\n")

    # Az NBR minden évre külön XML fájlt kínál
    # URL formátuma: nbrfxrates + év + .xml
    # Pl: nbrfxrates2015.xml, nbrfxrates2016.xml...
    evek = range(2015, 2026)

    # headers = böngészőnek látsszon a kérés
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }

    # Ide gyűjtjük az összes éves adatot
    osszes_adat = []

    for ev in evek:
        print(f"  Letöltés: {ev}...")

        # NBR XML URL összeállítása
        url = f"https://www.bnr.ro/files/xml/years/nbrfxrates{ev}.xml"

        # HTTP kérés küldése
        response = requests.get(url, headers=headers)

        # Ellenőrzés
        if response.status_code != 200:
            print(f"  ❌ Hiba {ev} letöltésénél! HTTP: {response.status_code}")
            continue

        # XML feldolgozása
        # ET.fromstring() = szövegből XML fa struktúra
        try:
            root = ET.fromstring(response.content)
        except ET.ParseError:
            print(f"  ❌ XML feldolgozási hiba {ev}-ben!")
            continue

        # Az NBR XML struktúrája:
        # <DataSet>
        #   <Body>
        #     <Cube date="2015-01-05">
        #       <Rate currency="EUR">4.5012</Rate>
        #       <Rate currency="USD">3.7234</Rate>
        #       ...
        #     </Cube>
        #   </Body>
        # </DataSet>

        # Namespace kezelés
        # Az NBR XML névteret használ - ezt meg kell adni
        ns = {"ns": "http://www.bnr.ro/xsd"}

        # Végigmegyünk minden napon (Cube elem)
        napi_count = 0
        for cube in root.findall(".//ns:Cube", ns):

            # Dátum kiszedése
            datum_str = cube.get("date")
            if not datum_str:
                continue

            # Dátum szövegből Python dátummá alakítás
            try:
                datum = date.fromisoformat(datum_str)
            except ValueError:
                continue

            # EUR árfolyam kiszedése
            # Végigmegyünk a devizákon és keressük az EUR-t
            for rate in cube.findall("ns:Rate", ns):
                if rate.get("currency") == "EUR":
                    try:
                        arfolyam = float(rate.text)
                        osszes_adat.append({
                            "datum": datum,
                            "arfolyam": arfolyam
                        })
                        napi_count += 1
                    except (ValueError, TypeError):
                        continue
                    break

        print(f"  ✅ {napi_count} nap letöltve")

    # Lista → DataFrame
    df = pd.DataFrame(osszes_adat)

    # Rendezés dátum szerint
    df = df.sort_values("datum").reset_index(drop=True)

    print(f"\n✅ Összesen: {len(df)} nap")
    print(f"   Első nap:   {df['datum'].min()}")
    print(f"   Utolsó nap: {df['datum'].max()}")
    print(f"   Min árfolyam: {df['arfolyam'].min():.4f}")
    print(f"   Max árfolyam: {df['arfolyam'].max():.4f}")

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
            "SELECT COUNT(*) FROM eur_ron WHERE datum = ?",
            sor["datum"]
        )

        if cursor.fetchone()[0] == 0:
            cursor.execute("""
                INSERT INTO eur_ron (datum, arfolyam)
                VALUES (?, ?)
            """,
                sor["datum"],
                float(sor["arfolyam"])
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
    print("=== EUR/RON Árfolyam Letöltő ===\n")

    # Kapcsolódás
    print("Kapcsolódás az adatbázishoz...")
    conn = kapcsolodas()
    print("Kapcsolódás sikeres!\n")

    # Letöltés
    df = eur_ron_letoltes()

    # Mentés
    adatok_mentese(df, conn)

    conn.close()
    print("\n=== Kész! ===")