import glob
import os
import rasterio
import numpy as np
import pandas as pd
from scipy import stats 

tiff_ordner = 'C:\\Users\\monic\\Documents\\NDVI'
dateien = sorted(glob.glob(os.path.join(tiff_ordner, '*.tif')))

with rasterio.open(dateien[0]) as src0:
    R, C = src0.shape
    anzahl_jahre = len(dateien)
    profil = src0.profile

zeitreihen_array = np.zeros((R, C, anzahl_jahre), dtype=np.float32)
jahres_namen = []

for k, datei_pfad in enumerate(dateien):
    try:
        with rasterio.open(datei_pfad) as src:
            aktuelles_band = src.read(1)
            nodata_value = src.nodata
            
            if nodata_value is not None:
                
                nodata_value_float = float(nodata_value)
                
                aktuelles_band[aktuelles_band == nodata_value_float] = np.nan
            
            if aktuelles_band.shape != (R, C):
                print(f"Warnung: Dimensionen von {os.path.basename(datei_pfad)} stimmen nicht überein.")
                continue
            
            zeitreihen_array[:, :, k] = aktuelles_band
            jahres_namen.append(os.path.basename(datei_pfad)[-8:-4]) 

    except Exception as e:
        print(f"Fehler beim Verarbeiten von {datei_pfad}: {e}")
print("Werte von Pixeln über Jahre in Array gespeichert")

jahres_zahlen = np.array([int(j) for j in jahres_namen], dtype=np.float32)
K = len(jahres_zahlen)
X = jahres_zahlen.reshape(1, 1, K)
Y = zeitreihen_array

# Mittelwerte
mean_Y = np.nanmean(Y, axis=2, keepdims=True)

#Kovarianz
numerator = np.nansum((X - np.nanmean(X, axis=2, keepdims=True)) * (Y - mean_Y), axis=2)

denominator = np.sum((X - np.mean(X, axis=2, keepdims=True))**2, axis=2)

trend_array = numerator / denominator



print(f"\nTrendberechnung abgeschlossen. Das Ergebnis-Array hat die Dimensionen: {trend_array.shape}")
# Minmax-Skalierung


trend_abs = np.abs(trend_array)

p_high = np.nanpercentile(trend_abs, 98) # zur Kontrastverstärkung

trend_clipped = np.clip(trend_abs, 0, p_high)

abs_min = np.nanmin(trend_abs)

print(f"Bereich: Min = {abs_min:.4f}, Max = {p_high:.4f}")

trend_magnitude_scaled = (trend_clipped - abs_min) / (p_high - abs_min)

print(f"Skalierter Bereich: Min = {np.nanmin(trend_magnitude_scaled)}, Max = {np.nanmax(trend_magnitude_scaled)}")

output_file_scaled = 'C:\\Users\\monic\\Documents\\Studium\\Geo\\Projektseminar_DeapLerning\\NDVI\\ndvi_trend_scaled.tif'
with rasterio.open(output_file_scaled, 'w', **profil) as dst:
    dst.write(trend_magnitude_scaled.astype(np.float32), 1)


profil.update(
    dtype=rasterio.float32, 
    count=1,
    nodata=np.nan
)

output_file = 'C:\\Users\\monic\\Documents\\NDVI\\ndvi_trend_map.tif'
with rasterio.open(output_file, 'w', **profil) as dst:
    dst.write(trend_array, 1)

print(f"Trend-Map erfolgreich gespeichert unter: {output_file}")