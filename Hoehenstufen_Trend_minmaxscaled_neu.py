import glob
import os
import rasterio
import numpy as np
import pandas as pd
from scipy import stats 


tiff_ordner = 'C:\\Users\\monic\\Documents\\greenest_compositeL8\\Inferenz\\Trend'
alle_dateien = sorted(glob.glob(os.path.join(tiff_ordner, '*.tif')))
dateien = []
jahres_namen_valid = []

for f in alle_dateien:
    name = os.path.basename(f)
        
    jahr_extrakt = name[0:4]
    if jahr_extrakt.isdigit():
        dateien.append(f)
        jahres_namen_valid.append(jahr_extrakt)

if not dateien:
    raise ValueError("Keine gültigen Zeitreihen-TIFs gefunden!")

print(f"Gefundene Jahre: {jahres_namen_valid}")

with rasterio.open(dateien[0]) as src0:
    R, C = src0.shape
    profil = src0.profile

anzahl_jahre = len(dateien)
zeitreihen_array = np.zeros((R, C, anzahl_jahre), dtype=np.float32)

for k, datei_pfad in enumerate(dateien):
    with rasterio.open(datei_pfad) as src:
        data = src.read(1).astype(np.float32)
        # NoData zu NaN
        if src.nodata is not None:
            data[data == src.nodata] = np.nan
        zeitreihen_array[:, :, k] = data

jahres_zahlen = np.array([int(j) for j in jahres_namen_valid], dtype=np.float64)
K = len(jahres_zahlen)
X = jahres_zahlen.reshape(1, 1, K)
Y = zeitreihen_array.astype(np.float64) 

# Mittelwerte
mean_Y = np.nanmean(Y, axis=2, keepdims=True)
mean_X = np.mean(X, axis=2, keepdims=True)

# Slope-Berechnung
numerator = np.nansum((X - mean_X) * (Y - mean_Y), axis=2)
denominator = np.sum((X - mean_X)**2, axis=2)


trend_array = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator!=0)


print(f"Trend-Statistik: Max={np.nanmax(trend_array)}, Min={np.nanmin(trend_array)}, Mean={np.nanmean(trend_array)}")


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
    
output_file_scaled = 'C:\\Users\\monic\\greenest_compositeL8\\Inferenz\\neu\\trend_scaled.tif'


output_file = 'C:\\Users\\monic\\Documents\\greenest_compositeL8\\Inferenz\\neu\\hoehenstufen_trend.tif'

save_final(trend_array, output_file, profil)          
save_final(trend_scaled, output_file_scaled, profil)




