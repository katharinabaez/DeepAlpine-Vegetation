import ee
import geemap 
import numpy as np


LON_MIN = 7.0
LAT_MIN = 45.5
LON_MAX = 14.0
LAT_MAX = 47.8


START_YEAR = 2018
END_YEAR = 2018
SEASON_START_MD = '02-01' 
SEASON_END_MD = '11-30'   
CLOUD_COVER_MAX = 50 
LANDSAT_COLLECTION_ID = 'LANDSAT/LC08/C02/T1_L2' # Landsat 8 Collection ID

# GEE Initialisierung
try:
    ee.Initialize(project="psvegetation")
    print("Google Earth Engine API erfolgreich initialisiert.")
except Exception as e:
    print(f"FEHLER bei der Initialisierung von GEE: {e}")
    exit()

# Untersuchungsgebiet (AOI) definieren
aoi = ee.Geometry.Rectangle(
    [LON_MIN, LAT_MIN, LON_MAX, LAT_MAX], 
    proj='EPSG:4326', 
    geodesic=False
)
print(f"AOI definiert.")


#Vorverarbeitung (Wolkenmaskierung & Scale Factors)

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
    # SR-Bänder haben den Faktor 0.0000275 und den Offset -0.2
    optical_bands = image.select('SR_B.*').multiply(0.0000275).add(-0.2)
    normalized_bands = optical_bands.add(0.2).divide(1.802)
    return image.addBands(normalized_bands, None, overwrite=True)


# NDVI Berechnung

def calculate_ndvi(image):
    
    ndvi = image.normalizedDifference(["SR_B5", "SR_B4"]).rename('NDVI') 
    ndvi_normalized = ndvi.select('NDVI').add(1).divide(2)

    return image.addBands(ndvi_normalized)

full_landsat_collection = ee.ImageCollection(LANDSAT_COLLECTION_ID) \
    .filterDate(f'{START_YEAR}-{SEASON_START_MD}', f'{END_YEAR}-{SEASON_END_MD}') \
    .filterBounds(aoi) \
    .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX))


collection_size = full_landsat_collection.size().getInfo()
print(f"Landsat 8 Szenen gefunden (max. {CLOUD_COVER_MAX}% Wolkenbedeckung, {START_YEAR}-{END_YEAR}): {collection_size}")

if collection_size == 0:
    print("ACHTUNG: Es wurden keine Bilder gefunden. Bitte passen Sie die Cloud-Abdeckung oder das Zeitfenster an.")
    exit()


ndvi_collection = full_landsat_collection \
    .map(mask_clouds_and_artifacts) \
    .map(apply_scale_factors) \
    .map(calculate_ndvi)


print("\nStarte jährliche Aggregation und Export-Tasks ")

for year in range(START_YEAR, END_YEAR + 1, 1): 
    year_start = f'{year}-{SEASON_START_MD}'
    year_end = f'{year}-{SEASON_END_MD}'
    

    annual_collection = ndvi_collection.filterDate(year_start, year_end)
    
    annual_count = annual_collection.size().getInfo()
    if annual_count == 0:
        print(f"WARNUNG: Keine Szenen für das Jahr {year} ({year_start} bis {year_end}) gefunden. Überspringe Export.")
        continue

    
    greenest = annual_collection.qualityMosaic('NDVI').clip(aoi)
    greenest= greenest.toFloat()
    exportbands=['SR_B1', 'SR_B2', 'SR_B3', 'SR_B4', 'SR_B5', 'SR_B7', 'NDVI']
    greenest = greenest.select(exportbands)
    

    EXPORT_FILENAME = f'Greenest_composite_{year}'
    TARGET_CRS = 'EPSG:3035'

    export_task = ee.batch.Export.image.toDrive(
        image=greenest,
        description=EXPORT_FILENAME,
        folder='GEE_Landsat8_Greenest_Composites_alps', # Spezieller Ordner für jährliche Exporte
        fileNamePrefix=EXPORT_FILENAME,
        scale=30, # Landsat-Auflösung
        maxPixels=1e13, 
        crs=TARGET_CRS,
        region=aoi,
        fileFormat='GeoTIFF'
    )
    

    export_task.start()
    print(f" Export-Task für {year} ({annual_count} Szenen) gestartet: '{EXPORT_FILENAME}'")

