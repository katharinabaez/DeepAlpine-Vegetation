import os
import shutil
import random

def split_dataset(base_dir, output_dir, train_ratio=0.8, val_ratio=0.1):
    img_src = os.path.join(base_dir, 'images')
    msk_src = os.path.join(base_dir, 'masks')

    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(output_dir, split, 'images'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, split, 'masks'), exist_ok=True)

    filenames = [f for f in os.listdir(img_src) if f.endswith('.tif')]
    random.shuffle(filenames)

    n = len(filenames)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    splits = {
        'train': filenames[:train_end],
        'val': filenames[train_end:val_end],
        'test': filenames[val_end:]
    }

    for split_name, files in splits.items():
        print(f"Kopiere {len(files)} Dateien in den {split_name}-Split...")
        for f in files:

            shutil.copy2(os.path.join(img_src, f), os.path.join(output_dir, split_name, 'images', f))

            shutil.copy2(os.path.join(msk_src, f), os.path.join(output_dir, split_name, 'masks', f))

    print("\nSplit abgeschlossen!")
    print(f"Struktur erstellt in: {output_dir}")

base_data = 'C:/Users/monic/Documents/Training_Data'
final_split_data = 'C:/Users/monic/Documents/Final_Dataset'

split_dataset(base_data, final_split_data)

