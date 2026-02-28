import glob
import os
import rasterio
import numpy as np
import pandas as pd
from scipy import stats 

#nochmalige Skalierung (zuerst in Hoehenstufen_Trend_minmaxscaled.py) da zuerst auf kleineres Untersuchungsgebiet zugeschnitten
input_trend_path = 'C:\\Users\\monic\\Documents\\greenest_compositeL8\\Inferenz\\clip\\hoehenstufen_trend_clip.tif'

with rasterio.open(input_trend_path) as src:
    data = src.read(1, masked=True)
    trend_array = data.filled(np.nan)
    new_profile = src.profile

trend_abs = np.abs(trend_array)
valid_mask = (trend_abs > 0) & (~np.isnan(trend_abs))
FINAL_NODATA=-9999.0
if np.any(valid_mask):
    abs_min = np.nanmin(trend_abs[valid_mask])
    p_high = np.nanpercentile(trend_abs[valid_mask], 98)
    trend_clipped = np.clip(trend_abs, 0, p_high)
    print(f"Echter Datenbereich gefunden: {abs_min} bis {p_high}")
    
    # Skalierung
    trend_scaled = (trend_clipped - abs_min) / (p_high - abs_min)
else:
    print("WARNUNG: Es wurde absolut keine Veränderung über die Jahre gefunden!")
    trend_scaled = np.zeros_like(trend_abs)


def save_final(data, path, prof):
    p = prof.copy()
    p.update(dtype=rasterio.float32, count=1, nodata=FINAL_NODATA)
    with rasterio.open(path, 'w', **p) as dst:
        dst.write(np.nan_to_num(data, nan=FINAL_NODATA).astype(np.float32), 1)
    
output_file_scaled = 'C:\\Users\\monic\\Documents\\greenest_compositeL8\\Inferenz\\clip\\trend_scaled_clip.tif'
        
save_final(trend_scaled, output_file_scaled, new_profile)