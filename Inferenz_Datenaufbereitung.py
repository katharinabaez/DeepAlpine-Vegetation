import os
import rasterio
import numpy as np
def sanitize_images(dataset_dir):
    files = [f for f in os.listdir(dataset_dir) if f.endswith('.tif')]
    
    
    
    for f in files:
        path = os.path.join(dataset_dir, f)
        with rasterio.open(path) as src:
            data = src.read()
            meta = src.meta.copy()
            data = np.nan_to_num(data, nan=0.0)
            clean_data = np.clip(data, 0, 1).astype(np.float32)
            
            meta.update(dtype='float32', nodata=0)
            
        with rasterio.open(path, 'w', **meta) as dst:
            dst.write(clean_data)

sanitize_images('C:/Users/monic/Documents/greenest_compositeL8/Inferenz/neu')