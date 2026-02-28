import arcpy
import geopandas as gpd
import pandas as pd
arcpy.env.snapRaster = "C:/Users/Documents/Landsat_Alpen_Merged.tif"
#zur Vereinfachung hier anstatt eine Schleife über alle verwendeten CLCplus Ausschnitt jeweils öfteres Ausführen der Code-Zeilen nur unter Veränderung des Dateinamens im Pfad
vegetation=gpd.read_file('C:/Users/Documents/CLCplus/CLMS_CLCplus_VECTOR_2018_PU125_03035_V1_1.gpkg')
vegetation.to_crs('EPSG:3035')
vegetation['LC_code18']=vegetation['LC_code18'].astype(int)
hoehenstufen=pd.read_excel('C:/Users/Documents/CLCplus/Vegetationshoehenstufen.xlsx')
vegetation=vegetation.merge(hoehenstufen, on="LC_code18")
vegetation.to_file('C:/Users/Documents/CLCplus/vegetationshoehenstufen125.shp')

import os
vegetation = 'C:/Users/Documents/CLCplus/vegetationshoehenstufen125.shp'
arcpy.env.snapRaster = "C:/Users/Documents/greenest_compositeL8/Landsat_Alpen_Merged.tif"

arcpy.conversion.FeatureToRaster(
    in_features=vegetation,
    field="label",
    out_raster='C:/Users/Documents/CLCplus/vegetationshoehenstufen125.tif',
    cell_size=30
)


# Pfade
mask_parts = ['C:/Users/Documents/CLCplus/vegetationshoehenstufen125.tif', 'C:/Users/monic/Documents/Studium/Geo/Projektseminar_DeapLerning/MyProject/CLCplus/vegetationshoehenstufen124.tif', 'C:/Users/monic/Documents/Studium/Geo/Projektseminar_DeapLerning/MyProject/CLCplus/vegetationshoehenstufen126.tif', 'C:/Users/monic/Documents/Studium/Geo/Projektseminar_DeapLerning/MyProject/CLCplus/vegetationshoehenstufen131.tif'] 
landsat_full = "C:/Users/Documents/greenest_compositeL8/Landsat_Alpen_Merged.tif"
merged_mask = 'C:/Users/Documents/maske_final_merged.tif'

# Umgebungen setzen
arcpy.env.overwriteOutput = True
arcpy.env.snapRaster = landsat_full
arcpy.env.extent = landsat_full
arcpy.env.outputCoordinateSystem = landsat_full

arcpy.env.resamplingMethod = "NEAREST"

arcpy.management.MosaicToNewRaster(
    input_rasters=mask_parts,
    output_location='C:/Users/Documents',
    raster_dataset_name_with_extension="maske_final_merged.tif",
    pixel_type="8_BIT_UNSIGNED",
    cellsize=30,
    number_of_bands=1,
    mosaic_method="FIRST" 
)


merged_mask = 'C:/Users/Documents/maske_final_merged.tif'

temp_int_raster = arcpy.sa.Int(merged_mask)


import arcpy
from arcpy.sa import *

arcpy.env.mask = landsat_full

out_extract = ExtractByMask(temp_int_raster, landsat_full)

out_extract.save('C:/Users/Documents/maske_ganzzahlig.tif')

import arcpy
from arcpy.sa import *

# Pfade
mask_mit_rand = 'C:/Users/Documents/maske_ganzzahlig.tif'

# 'MINOF' berechnet den kleinstmöglichen Extent, der alle Daten enthält
arcpy.env.extent = "MINOF" 
arcpy.env.snapRaster = landsat_full 


# Durch 'env.extent = MINOF' wird der leere Rand abgeschnitten.
maske_tight = arcpy.sa.Raster(mask_mit_rand)
maske_tight.save('C:/Users/Documents/maske_final_tight.tif')

print("Maske wurde auf den Datenbereich zugeschnitten.")

# 3. Nun das Landsat-Bild anpassen
arcpy.env.extent = 'C:/Users/Documents/maske_final_tight.tif'

out_landsat = ExtractByMask(landsat_full, 'C:/Users/Documents/maske_final_tight.tif')
out_landsat.save('C:/Users/Documents/landsat_final_small.tif')

print("Landsat-Bild ist jetzt deckungsgleich und klein!")