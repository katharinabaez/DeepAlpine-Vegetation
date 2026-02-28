import os
import torch
import rasterio
import numpy as np
from torch.utils.data import Dataset, DataLoader
from tqdm.notebook import tqdm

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



import torch.nn as nn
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


if __name__ == "__main__":
    from torch.optim import Adam

    # Device Check
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Parameter
    NUM_BANDS = 7  #Landsat-Bänder
    NUM_CLASSES = 5 #Klassen 0, 1, 2, 3, 4
    BATCH_SIZE = 8
    LEARNING_RATE = 1e-4
    EPOCHS = 50

    # Modell initialisieren
    model = UNet(n_channels=NUM_BANDS, n_classes=NUM_CLASSES).to(device)

    # Optimizer und Loss-Funktion
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()


    dataset_path = "/content/data/Vegetation_Trainingdaten"

    train_ds = LandsatDataset(dataset_path, split='train')
    val_ds   = LandsatDataset(dataset_path, split='val')

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
    best_val_loss = float('inf')

    history_file = "training_history.txt"

    with open(history_file, "w") as f:
        f.write("epoch;train_loss;val_loss\n")

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=True)
        
        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)
            
            # Forward Pass: Vorhersage berechnen
            outputs = model(images)
            loss = criterion(outputs, masks)
            
            # Backward Pass: Fehler korrigieren
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            current_loss = loss.item()
            train_loss += current_loss
            loop.set_postfix(loss=f"{current_loss:.4f}")
        
        # Validierung am Ende jeder Epoche
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(device), masks.to(device)
                outputs = model(images)
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
        print(f"Epoch {epoch+1}/{EPOCHS} | Train Loss: {train_loss/len(train_loader):.4f} | Val Loss: {val_loss/len(val_loader):.4f}")
        current_val_loss = val_loss / len(val_loader)
        if current_val_loss < best_val_loss:
            best_val_loss = current_val_loss
            save_path = "/content/drive/MyDrive/best_unet_model.pth"
            torch.save(model.state_dict(), save_path)
            print(f"  --> Bestes Modell gespeichert! (Val Loss: {best_val_loss:.4f})")
    
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)

        # In die Textdatei schreiben (anhängen)
        with open(history_file, "a") as f:
            f.write(f"{epoch+1};{avg_train_loss:.4f};{avg_val_loss:.4f}\n")