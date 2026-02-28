import torch
from sklearn.metrics import jaccard_score
import pandas as pd
import numpy as np
import os
import rasterio
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import torch.nn as nn

class LandsatDataset(Dataset):
    def __init__(self, root_dir, split='train', transform=None):

        self.img_dir = os.path.join(root_dir, split, 'images')
        self.msk_dir = os.path.join(root_dir, split, 'masks')
        self.filenames = [f for f in os.listdir(self.img_dir) if f.endswith('.tif')]
        self.transform = transform

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.filenames[idx])
        msk_path = os.path.join(self.msk_dir, self.filenames[idx])

        with rasterio.open(img_path) as src:
            image = src.read().astype(np.float32) 

        with rasterio.open(msk_path) as src:
            mask = src.read(1).astype(np.int64) 

        # Data Augmentation
        if self.transform:
            image = np.moveaxis(image, 0, -1)
            augmented = self.transform(image=image, mask=mask)
            image = augmented['image']
            mask = augmented['mask']
            image = np.moveaxis(image, -1, 0)

        return torch.from_numpy(image), torch.from_numpy(mask)
    
import torch.nn.functional as F

class DoubleConv(nn.Module):
    """(Convolution => BatchNorm => ReLU) * 2"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes

        # Encoder (Abwärtspfad)
        self.inc = DoubleConv(n_channels, 64)
        self.down1 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(64, 128))
        self.down2 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(128, 256))
        self.down3 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(256, 512))
        
        # Bottleneck
        self.down4 = nn.Sequential(nn.MaxPool2d(2), DoubleConv(512, 1024))

        # Decoder (Aufwärtspfad + Skip Connections)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up_conv1 = DoubleConv(1024, 512)
        
        self.up2 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.up_conv2 = DoubleConv(512, 256)
        
        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up_conv3 = DoubleConv(256, 128)
        
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up_conv4 = DoubleConv(128, 64)
        
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        # Decoder mit Skip-Connections (Concat)
        x = self.up1(x5)
        x = torch.cat([x, x4], dim=1)
        x = self.up_conv1(x)
        
        x = self.up2(x)
        x = torch.cat([x, x3], dim=1)
        x = self.up_conv2(x)
        
        x = self.up3(x)
        x = torch.cat([x, x2], dim=1)
        x = self.up_conv3(x)
        
        x = self.up4(x)
        x = torch.cat([x, x1], dim=1)
        x = self.up_conv4(x)
        
        return self.outc(x)

model_path = "C:/Users/Documents/best_unet_model.pth"
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(n_channels=7, n_classes=5).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

import rasterio
from rasterio.windows import Window
import numpy as np
import torch
from tqdm import tqdm


def predict_large_scene(model, input_tif, output_tif, device, patch_size=256):
    model.eval()
    
    with rasterio.open(input_tif) as src:
        profile = src.profile.copy()
        profile.update(count=1, dtype=rasterio.uint8, nodata=0)
        
        h, w = src.height, src.width
        
        with rasterio.open(output_tif, 'w', **profile) as dst:
            for y in tqdm(range(0, h, patch_size), desc="Verarbeite Zeilen"):
                for x in range(0, w, patch_size):
                    
                    
                    window = Window(x, y, min(patch_size, w - x), min(patch_size, h - y))
                    
                    
                    tile = src.read(window=window).astype(np.float32)
                    
                    p_h, p_w = tile.shape[1], tile.shape[2]
                    if p_h != patch_size or p_w != patch_size:
                        padded_tile = np.zeros((src.count, patch_size, patch_size), dtype=np.float32)
                        padded_tile[:, :p_h, :p_w] = tile
                        tile = padded_tile

                    
                    input_tensor = torch.from_numpy(tile).unsqueeze(0).to(device)
                    
                    with torch.no_grad():
                        output = model(input_tensor)
                        pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

                    final_pred = pred[:p_h, :p_w].astype(np.uint8)
                    dst.write(final_pred, 1, window=window)
    
                    

#Anwendung
input_path = "C:/Users/Documents/greenest_compositeL8/Inferenz/Greenest_composite_2020.tif"
output_path = "C:/Users/Documents/greenest_compositeL8/Inferenz/2020_hoehenstufen_karte.tif"
predict_large_scene(model, input_path, output_path, device)
