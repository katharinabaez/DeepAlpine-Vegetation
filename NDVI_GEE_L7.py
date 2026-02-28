import ee
import geemap 
import numpy as np

# --- Konfiguration ---
LON_MIN = 10.45 
LAT_MIN = 46.60
LON_MAX = 11.25
LAT_MAX = 47.25


START_YEAR = 2012
END_YEAR = 2014
SEASON_START_MD = '02-01' # Monat-Tag für den Saisonbeginn (Februar)
SEASON_END_MD = '11-30'   # Monat-Tag für das Saisonende (November)
CLOUD_COVER_MAX = 50 
LANDSAT_COLLECTION_ID = 'LANDSAT/LE07/C02/T1_L2' # Landsat 7 Collection ID (passend für 2000er)

# --- GEE Initialisierung ---
try:
    ee.Initialize(project="psvegetation")
    print("Google Earth Engine API erfolgreich initialisiert.")
except Exception as e:
    print(f"FEHLER bei der Initialisierung von GEE: {e}")
    exit()

# 1. Untersuchungsgebiet (AOI) definieren
aoi = ee.Geometry.Rectangle(
    [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], 
    proj='EPSG:4326', 
    geodesic=False
)
print(f"AOI definiert.")


# --- T3.1 Vorverarbeitung (Wolkenmaskierung & Scale Factors) ---

def mask_clouds_and_artifacts(image):
    """ 
    Maskiert Wolken, Wolkenschatten und Schnee/Eis basierend auf dem QA_PIXEL-Band.
    Dies reduziert die Datenmenge drastisch und beschleunigt die Berechnung. 
    """
    qa_band = image.select('QA_PIXEL')
    
    # Bits für Wolkenschatten (3), Wolke (4) und Schnee/Eis (5) 
    cloud_shadow_bit = 3 
    cloud_bit = 4        
    snow_bit = 5         
    
    # Maske erstellen: 0 = Clear, 1 = Schlecht
    mask = qa_band.bitwiseAnd(1 << cloud_shadow_bit).eq(0) \
        .And(qa_band.bitwiseAnd(1 << cloud_bit).eq(0)) \
        .And(qa_band.bitwiseAnd(1 << snow_bit).eq(0))

    # Maske auf das Bild anwenden (Pixel, die nicht 'clear' sind, werden entfernt)
    return image.updateMask(mask)


def apply_scale_factors(image):
    """ Skaliert die Surface Reflectance (SR) Bänder von 16-bit int in float (0.0 bis 1.0). """
    # SR-Bänder haben den Faktor 0.0000275 und den Offset -0.2
    optical_bands = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
    # Ersetze die unskalierten Bänder durch die neuen skalierten Bänder
    return image.addBands(optical_bands, None, overwrite=True)


# --- T3.2 NDVI Berechnung (pro Bild) ---

def calculate_ndvi(image):
    """ Berechnet den NDVI für ein einzelnes Landsat 5/7 Bild (NIR=B4, Red=B3). """
    
    ndvi = image.normalizedDifference(["SR_B4", "SR_B3"]).rename('NDVI') 
    
    # Füge das NDVI-Band hinzu und behalte nur dieses.
    return image.addBands(ndvi).select('NDVI').copyProperties(image, ['system:time_start'])


# --- Pipeline: Datenerfassung, Filterung, Berechnung ---

# 1. Daten laden und filtern (Gesamter Zeitraum 1990-1999)
# Wir laden die gesamte Kollektion, die wir dann jährlich filtern
full_landsat_collection = ee.ImageCollection(LANDSAT_COLLECTION_ID) \
    .filterDate(f'{START_YEAR}-{SEASON_START_MD}', f'{END_YEAR}-{SEASON_END_MD}') \
    .filterBounds(aoi) \
    .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX)) # Filtert nach Metadaten-Wolkenbedeckung

# WICHTIG: Die .getInfo() Methode führt eine clientseitige Anfrage durch, um die Größe zu prüfen.
collection_size = full_landsat_collection.size().getInfo()
print(f"Landsat 5 Szenen gefunden (max. {CLOUD_COVER_MAX}% Wolkenbedeckung, {START_YEAR}-{END_YEAR}): {collection_size}")

if collection_size == 0:
    print("ACHTUNG: Es wurden keine Bilder gefunden. Bitte passen Sie die Cloud-Abdeckung oder das Zeitfenster an.")
    exit()

# 2. Skalierung und NDVI auf jedes Bild anwenden (einmalig für die gesamte Collection)
ndvi_collection = full_landsat_collection \
    .map(mask_clouds_and_artifacts) \
    .map(apply_scale_factors) \
    .map(calculate_ndvi)

# 3. JÄHRLICHE Aggregation und Export 
print("\n--- Starte jährliche Aggregation und Export-Tasks ---")

for year in range(START_YEAR, END_YEAR + 1, 1): 
    year_start = f'{year}-{SEASON_START_MD}'
    year_end = f'{year}-{SEASON_END_MD}'
    
    # Filtern der gesamten NDVI-Collection nach dem aktuellen Jahr
    annual_collection = ndvi_collection.filterDate(year_start, year_end)
    
    # Prüfen, ob für dieses Jahr Szenen vorhanden sind
    annual_count = annual_collection.size().getInfo()
    if annual_count == 0:
        print(f"WARNUNG: Keine Szenen für das Jahr {year} ({year_start} bis {year_end}) gefunden. Überspringe Export.")
        continue

    # Berechnen des jährlichen Durchschnitts und Beschneiden auf das AOI
    mean_ndvi_image = annual_collection.mean().clip(aoi)
    
    # Export-Logik
    EXPORT_FILENAME = f'NDVI_Avg_{year}'

    # Export-Task erstellen
    export_task = ee.batch.Export.image.toDrive(
        image=mean_ndvi_image,
        description=EXPORT_FILENAME,
        folder='GEE_Annual_NDVI_Exports', # Spezieller Ordner für jährliche Exporte
        fileNamePrefix=EXPORT_FILENAME,
        scale=30, # Landsat-Auflösung
        region=aoi.bounds(),
        fileFormat='GeoTIFF'
    )
    
    # Task starten
    export_task.start()
    print(f"✅ Export-Task für {year} ({annual_count} Szenen) gestartet: '{EXPORT_FILENAME}'")

print("\nAlle jährlichen Export-Tasks wurden an GEE übermittelt.")
print("BITTE ÜBERPRÜFEN SIE DEN GEE CODE EDITOR (Tasks-Tab), um alle Tasks manuell zu starten (RUN-Button).")
