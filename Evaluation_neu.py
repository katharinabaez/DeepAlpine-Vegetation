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


def evaluate_test_set(model, test_loader, num_classes, device):
    model.eval()
    all_preds = []
    all_masks = []
    
    print("Starte Evaluation auf dem Test-Set...")
    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Test-Set Fortschritt"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1)
            
            all_preds.append(preds.cpu().numpy().flatten())
            all_masks.append(masks.numpy().flatten())
    all_preds = np.concatenate(all_preds)
    all_masks = np.concatenate(all_masks)

    # IoU pro Klasse
    iou_scores = jaccard_score(all_masks, all_preds, average=None, labels=range(num_classes))
    
    return iou_scores, all_preds, all_masks

if __name__ == '__main__':
    dataset_path = "C:/Users/monic/Documents/Vegetation_Trainingdaten" 
    model_path = "C:/Users/monic/Documents/best_unet_model.pth"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = UNet(n_channels=7, n_classes=5).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    test_ds = LandsatDataset(dataset_path, split='test')
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, num_workers=0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    num_classes = 5
    iou_results, all_preds, all_masks = evaluate_test_set(model, test_loader, num_classes, device)

    class_names = ["Keine Vegetation", "Montane Stufe", "Subalpine Stufe", "Alpine Stufe", "Nivale Stufe"]
    results_df = pd.DataFrame({
        'Vegetationshoehnstufe': class_names,
        'IoU Score': iou_results
    })

    print("\n--- Finale Test-Ergebnisse ---")
    print(results_df)
    results_df.to_excel("Landsat_Ergebnisse_IoU.xlsx", index=False)
    print(f"\nMittlere IoU (mIoU): {np.mean(iou_results):.4f}")

import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

class_names = ["Keine Vegetation", "Montan", "Subalpin", "Alpin", "Nival"]

cm = confusion_matrix(all_masks, all_preds)

cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]


plt.figure(figsize=(10, 8))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Greens",
            xticklabels=class_names, yticklabels=class_names)
plt.title("Verwechslungsmatrix der Höhenstufen")
plt.ylabel("Wahre Stufe (Maske)")
plt.xlabel("Vorhergesagte Stufe (Modell)")
plt.savefig("confusionmatrix.pdf")


