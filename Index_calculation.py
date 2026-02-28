import rasterio
import numpy as np

# CHANGE paths
file1 = "C:/Users/monic/Documents/ndvi_trend_scaled_clip.tif"
file2 = "C:/Users/monic/Documents/Index_calculation/trend_scaled_clip.tif"
output = "C:/Users/monic/Documents/Index_calculation/Index_result.tif"

with rasterio.open(file1) as raster1, rasterio.open(file2) as raster2:
    # read bands
    band1 = raster1.read(1)
    band2 = raster2.read(1)
    
    
    profile = raster1.profile
    profile.update(dtype=rasterio.float32, nodata=-9999.0)
    nodata_value = raster1.nodata
    invalid_mask = (band1 == nodata_value) | (band2 == nodata_value)
    
    # CALCULATION
    new_raster = (band1+band2)/2

    new_raster[invalid_mask] = -9999.0
    
    # save the new raster
    with rasterio.open(output, 'w', **profile) as dst:
        dst.write(new_raster.astype(rasterio.float32), 1)