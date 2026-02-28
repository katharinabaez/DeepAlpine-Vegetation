import ee
import geemap 
import numpy as np

#Grenzkoordinaten rechteckiges Untersuchungsgebiet Ötztaler Alpen
LON_MIN = 10.45 
LAT_MIN = 46.60
LON_MAX = 11.25
LAT_MAX = 47.25


START_YEAR = 1990
END_YEAR = 2011
SEASON_START_MD = '02-01' 
SEASON_END_MD = '11-30' 
CLOUD_COVER_MAX = 50 
LANDSAT_COLLECTION_ID = 'LANDSAT/LT05/C02/T1_L2' # Landsat 5 Collection ID

# GEE Initialisierung
try:
    ee.Initialize(project="psvegetation")
    print("Google Earth Engine API erfolgreich initialisiert.")
except Exception as e:
    print(f"FEHLER bei der Initialisierung von GEE: {e}")
    exit()

# Definition Untersuchungsgebiet
aoi = ee.Geometry.Rectangle(
    [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], 
    proj='EPSG:4326', 
    geodesic=False
)
print(f"AOI definiert.")


# Vorverarbeitung

def mask_clouds_and_artifacts(image):
   
    qa_band = image.select('QA_PIXEL')
    cloud_shadow_bit = 3 
    cloud_bit = 4        
    snow_bit = 5         
    
    mask = qa_band.bitwiseAnd(1 << cloud_shadow_bit).eq(0) \
        .And(qa_band.bitwiseAnd(1 << cloud_bit).eq(0)) \
        .And(qa_band.bitwiseAnd(1 << snow_bit).eq(0))

    return image.updateMask(mask)


def apply_scale_factors(image):
    # Skalierung SR-Bänder (haben den Faktor 0.0000275 und den Offset -0.2)
    optical_bands = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
    return image.addBands(optical_bands, None, overwrite=True)


# NDVI Berechnung (pro Bild)

def calculate_ndvi(image):
    
    ndvi = image.normalizedDifference(["SR_B4", "SR_B3"]).rename('NDVI') 
    return image.addBands(ndvi).select('NDVI').copyProperties(image, ['system:time_start'])

full_landsat_collection = ee.ImageCollection(LANDSAT_COLLECTION_ID) \
    .filterDate(f'{START_YEAR}-{SEASON_START_MD}', f'{END_YEAR}-{SEASON_END_MD}') \
    .filterBounds(aoi) \
    .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX)) 


collection_size = full_landsat_collection.size().getInfo()
print(f"Landsat 5 Szenen gefunden (max. {CLOUD_COVER_MAX}% Wolkenbedeckung, {START_YEAR}-{END_YEAR}): {collection_size}")

if collection_size == 0:
    print("ACHTUNG: Es wurden keine Bilder gefunden. Bitte passen Sie die Cloud-Abdeckung oder das Zeitfenster an.")
    exit()

# Anwendung Skalierung, Maskierung und NDVI auf jedes Bild
ndvi_collection = full_landsat_collection \
    .map(mask_clouds_and_artifacts) \
    .map(apply_scale_factors) \
    .map(calculate_ndvi)

# Jährliche Aggregation und Export 
print("\n--- Starte jährliche Aggregation und Export-Tasks ---")

for year in range(START_YEAR, END_YEAR + 1, 1): 
    year_start = f'{year}-{SEASON_START_MD}'
    year_end = f'{year}-{SEASON_END_MD}'
    
    annual_collection = ndvi_collection.filterDate(year_start, year_end)
    
    annual_count = annual_collection.size().getInfo()
    if annual_count == 0:
        print(f"WARNUNG: Keine Szenen für das Jahr {year} ({year_start} bis {year_end}) gefunden. Überspringe Export.")
        continue

    # Berechnen des jährlichen Durchschnitts und Beschneiden auf die AOI
    mean_ndvi_image = annual_collection.mean().clip(aoi)
    
    EXPORT_FILENAME = f'NDVI_Avg_{year}'

    # Export-Task erstellen
    export_task = ee.batch.Export.image.toDrive(
        image=mean_ndvi_image,
        description=EXPORT_FILENAME,
        folder='GEE_Annual_NDVI_Exports_L5', 
        fileNamePrefix=EXPORT_FILENAME,
        scale=30, 
        region=aoi.bounds(),
        fileFormat='GeoTIFF'
    )
    
    # Task starten
    export_task.start()
    print(f" Export-Task für {year} ({annual_count} Szenen) gestartet: '{EXPORT_FILENAME}'")

print("\nAlle jährlichen Export-Tasks wurden an GEE übermittelt.")
