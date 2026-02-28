import os
import rasterio
import numpy as np
from rasterio.windows import Window

def create_tiles_with_overlap(image_path, mask_path, output_dir, tile_size=256, overlap=128):
    img_tile_dir = os.path.join(output_dir, 'images')
    msk_tile_dir = os.path.join(output_dir, 'masks')
    os.makedirs(img_tile_dir, exist_ok=True)
    os.makedirs(msk_tile_dir, exist_ok=True)

    step_size = tile_size - overlap 

    with rasterio.open(image_path) as src_img, rasterio.open(mask_path) as src_msk:
        height, width = src_img.shape
        
        for y in range(0, height - tile_size + 1, step_size):
            for x in range(0, width - tile_size + 1, step_size):
                
                window = Window(x, y, tile_size, tile_size)
                
                img_tile = src_img.read(window=window)
                msk_tile = src_msk.read(window=window)

                # No Data Werte werden für Modell 0
                msk_tile = np.where(msk_tile < 0, 0, msk_tile)
                msk_tile = np.where(msk_tile > 255, 0, msk_tile)
                
                
                if np.any(msk_tile > 0):
                    tile_name = f"tile_y{y}_x{x}.tif"
                    
                    
                    meta = src_img.meta.copy()
                    meta.update({
                        "width": tile_size,
                        "height": tile_size,
                        "transform": src_img.window_transform(window),
                        "nodata": 0 
                    })

                    with rasterio.open(os.path.join(img_tile_dir, tile_name), 'w', **meta) as dst:
                        dst.write(img_tile)

                    
                    msk_meta = meta.copy()
                    msk_meta.update({
                        "dtype": 'uint8',
                        "count": 1,
                        "nodata": 0
                    })
                    
                    with rasterio.open(os.path.join(msk_tile_dir, tile_name), 'w', **msk_meta) as dst:
                    
                        dst.write(msk_tile.astype('uint8'))

    print(f"Tiling mit Overlap fertig! Patches in {output_dir}")

image_path = 'C:/Users/monic/Documents/landsat_final_small.tif'
mask_path = 'C:/Users/monic/Documents/maske_final_tight.tif'
output_dir = 'C:/Users/monic/Documents/Training_Data'

create_tiles_with_overlap(image_path, mask_path, output_dir, tile_size=256, overlap=128)

import os
import rasterio
import numpy as np
from rasterio.windows import Window

# Da nicht Masken und feature nicht gleich groß, werden no-data patches gelöscht

def cleanup_nodata_patches(dataset_dir, min_data_ratio=0.1):
    img_dir = os.path.join(dataset_dir, 'images')
    msk_dir = os.path.join(dataset_dir, 'masks')
    
    files = [f for f in os.listdir(msk_dir) if f.endswith('.tif')]
    deleted_count = 0


    for f in files:
        msk_path = os.path.join(msk_dir, f)
        
        with rasterio.open(msk_path) as src:
            mask = src.read(1)

            num_valid_pixels = np.sum(mask > 0) 
            data_ratio = num_valid_pixels / mask.size
            
            if data_ratio < min_data_ratio:
                src.close() 
                try:
                    os.remove(msk_path)
                    img_path = os.path.join(img_dir, f)
                    if os.path.exists(img_path):
                        os.remove(img_path)
                    deleted_count += 1
                except PermissionError:
                    continue

    print(f"Fertig! {deleted_count} NoData-Patches wurden erfolgreich entfernt.")



# Anwendung
cleanup_nodata_patches('C:/Users/monic/Documents/Training_Data', min_data_ratio=0.1)

#da immer noch große no-data Bereiche erneute Bereinigung
import os
import rasterio
import numpy as np

def cleanup_final_attempt(dataset_dir, min_data_ratio=0.05):
    img_dir = os.path.join(dataset_dir, 'images')
    msk_dir = os.path.join(dataset_dir, 'masks')
    
    files = [f for f in os.listdir(msk_dir) if f.endswith('.tif')]
    deleted_count = 0



    for f in files:
        msk_path = os.path.join(msk_dir, f)
        
        with rasterio.open(msk_path) as src:
            mask = src.read(1)
            

            valid_mask = (mask >= 1) & (mask <= 5)
            num_valid_pixels = np.sum(valid_mask)
            data_ratio = num_valid_pixels / mask.size

            if num_valid_pixels == 0 and deleted_count < 1:
                print(f"Debug {f}: Max={mask.max()}, Min={mask.min()}, Valid Pixels={num_valid_pixels}")

        if data_ratio < min_data_ratio:
            try:
                os.remove(msk_path)
                img_path = os.path.join(img_dir, f)
                if os.path.exists(img_path):
                    os.remove(img_path)
                deleted_count += 1
            except PermissionError:
                continue

    print(f"Erfolg! {deleted_count} Patches wurden entfernt.")

cleanup_final_attempt('C:/Users/monic/Documents/Training_Data', min_data_ratio=0.1)

import os
import rasterio
import numpy as np

msk_dir = 'C:/Users/monic/Documents/Training_Data/masks'
remaining_files = os.listdir(msk_dir)



def final_sanitize(dataset_dir):
    msk_dir = os.path.join(dataset_dir, 'masks')
    files = [f for f in os.listdir(msk_dir) if f.endswith('.tif')]
    
    
    for f in files:
        path = os.path.join(msk_dir, f)
        with rasterio.open(path) as src:
            data = src.read(1)
            meta = src.meta.copy()
            
            clean_data = np.where((data >= 1) & (data <= 4), data, 0).astype(np.uint8)
            
            meta.update(dtype='uint8', nodata=0)
            
        with rasterio.open(path, 'w', **meta) as dst:
            dst.write(clean_data, 1)



final_sanitize('C:/Users/monic/Documents/Training_Data')


import os
import rasterio
import numpy as np

def sanitize_images(dataset_dir):
    img_dir = os.path.join(dataset_dir, 'images')
    files = [f for f in os.listdir(img_dir) if f.endswith('.tif')]
    
    
    for f in files:
        path = os.path.join(img_dir, f)
        with rasterio.open(path) as src:
            data = src.read()
            meta = src.meta.copy()
            
            clean_data = np.clip(data, 0, 1).astype(np.float32)
            
            meta.update(dtype='float32', nodata=0)
            
        with rasterio.open(path, 'w', **meta) as dst:
            dst.write(clean_data)

sanitize_images('C:/Users/monic/Documents/Training_Data')