import glob
import os
import rasterio
import numpy as np
import pandas as pd
from scipy import stats 
#nochmalige Skalierung (ursprünlgich in NDVI_Trend_minmaxscaled.py), da erstmal auf kleineres Untersuchungsgebiet zugeschnitten
input_trend_path = 'C:\\Users\\monic\\Documents\\NDVI\\NDVI_trend_clip.tif'

with rasterio.open(input_trend_path) as src:
    data = src.read(1, masked=True)
    trend_array = data.filled(np.nan)
    new_profile = src.profile

trend_abs = np.abs(trend_array)

p_high = np.nanpercentile(trend_abs, 98) 

trend_clipped = np.clip(trend_abs, 0, p_high)

abs_min = np.nanmin(trend_abs)

print(f"Bereich: Min = {abs_min:.4f}, Max = {p_high:.4f}")

trend_magnitude_scaled = (trend_clipped - abs_min) / (p_high - abs_min)

print(f"Skalierter Bereich: Min = {np.nanmin(trend_magnitude_scaled)}, Max = {np.nanmax(trend_magnitude_scaled)}")

output_file_scaled = 'C:\\Users\\monic\\Documents\\Studium\\Geo\\Projektseminar_DeapLerning\\NDVI\\ndvi_trend_scaled_clip.tif'
with rasterio.open(output_file_scaled, 'w', **new_profile) as dst:
    dst.write(trend_magnitude_scaled.astype(np.float32), 1)