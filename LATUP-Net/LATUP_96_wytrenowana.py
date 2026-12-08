import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset
from torch import nn
from torch.utils.data import DataLoader
import time

class DiceBCELoss(nn.Module):
    def forward(self, pred, target, smooth=1.0):
        bce_weight = 0.5

        pred_clipped = torch.clamp(pred, min=1e-7, max=1 - 1e-7)
        bce = nn.functional.binary_cross_entropy(pred_clipped, target, reduction='mean')

        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)

        intersection = (pred_flat * target_flat).sum()
        dice_loss = 1 - ((2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth))

        combo_loss = bce_weight * bce + (1 - bce_weight) * dice_loss

        return combo_loss


class BratsDataset(Dataset):
    def __init__(self, folder, mode='train', cache_data=True):
        self.baza = folder
        self.skany_paths = sorted(glob.glob(os.path.join(self.baza, '*_skan.pt')))

        self.mode = mode
        self.cache_data = cache_data
        self.cache = {}

    def __len__(self):
        return len(self.skany_paths)

    def __getitem__(self, idx):
        if self.cache_data and idx in self.cache:
            skan_tensor, maska_tensor = self.cache[idx]
        else:
            skan_path = self.skany_paths[idx]
            maska_path = skan_path.replace('_skan.pt', '_maska.pt')

            skan_tensor = torch.load(skan_path, weights_only=True)
            maska_tensor = torch.load(maska_path, weights_only=True)

            if self.cache_data:
                self.cache[idx] = (skan_tensor, maska_tensor)

        if self.mode == 'train':
            c = 96
            _, D, H, W = skan_tensor.shape

            if np.random.rand() < 0.2 and maska_tensor.sum() > 0:
                indeksy_guza = torch.nonzero(maska_tensor[0])
                wybrany_piksel = indeksy_guza[np.random.randint(0, len(indeksy_guza))]

                center_z, center_y, center_x = wybrany_piksel

                z = max(0, min(center_z.item() - c // 2, D - c))
                y = max(0, min(center_y.item() - c // 2, H - c))
                x = max(0, min(center_x.item() - c // 2, W - c))
            else:
                z = np.random.randint(0, max(1, D - c + 1))
                y = np.random.randint(0, max(1, H - c + 1))
                x = np.random.randint(0, max(1, W - c + 1))

            skan_tensor = skan_tensor[:, z:z + c, y:y + c, x:x + c]
            maska_tensor = maska_tensor[:, z:z + c, y:y + c, x:x + c]

            if np.random.rand() < 0.5:
                skan_tensor = torch.flip(skan_tensor, dims=[1])
                maska_tensor = torch.flip(maska_tensor, dims=[1])
            if np.random.rand() < 0.5:
                skan_tensor = torch.flip(skan_tensor, dims=[2])
                maska_tensor = torch.flip(maska_tensor, dims=[2])
            if np.random.rand() < 0.5:
                skan_tensor = torch.flip(skan_tensor, dims=[3])
                maska_tensor = torch.flip(maska_tensor, dims=[3])

        return skan_tensor, maska_tensor


class PC(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)

        # Gałąź 1x1x1
        self.road_1 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=1, padding=0),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=2, stride=2)
        )

        # Gałąź 3x3x3
        self.road_3 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=2, stride=2)
        )

        # Gałąź 5x5x5 zamieniona na dwa sploty 3x3x3
        self.road_5 = nn.Sequential(
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.InstanceNorm3d(out_channels),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=2, stride=2)
        )

    def forward(self, x):
        x = self.conv(x)
        skip_connection_1 = x

        out1 = self.road_1(x)  # Zmniejszony wymiar przestrzenny (np. 128 -> 64)
        out2 = self.road_3(x)
        out3 = self.road_5(x)

        return skip_connection_1, torch.cat([out1, out2, out3], dim=1)


class AtentionBlock(nn.Module):
    def __init__(self, in_channels, hidden=8):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool3d(1)

        self.excitation = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=1),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(hidden, in_channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        s = self.squeeze(x)
        wagi = self.excitation(s)
        return x * wagi


class LATUPnet(nn.Module):
    def __init__(self):
        super().__init__()

        self.down_1 = nn.Conv3d(32, 32, kernel_size=2, stride=2)
        self.down_2 = nn.Conv3d(64, 64, kernel_size=2, stride=2)
        self.upsampling = nn.Upsample(scale_factor=2, mode='nearest')

        self.PC = PC(3, 16)

        self.encoder_1 = nn.Sequential(
            AtentionBlock(48),
            nn.Conv3d(48, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Dropout3d(0.2)
        )

        self.encoder_2 = nn.Sequential(
            AtentionBlock(32),
            nn.Conv3d(32, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            nn.Dropout3d(0.2)
        )

        self.bottleneck = AtentionBlock(64)

        self.decoder_1 = nn.Sequential(
            nn.Conv3d(128, 64, kernel_size=3, padding=1),
            nn.InstanceNorm3d(64),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            AtentionBlock(64),
            nn.Dropout3d(0.2),

            nn.Conv3d(64, 64, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True)
        )

        self.decoder_2 = nn.Sequential(
            nn.Conv3d(96, 48, kernel_size=3, padding=1),
            nn.InstanceNorm3d(48),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(48, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            AtentionBlock(48),
            nn.Dropout3d(0.2),

            nn.Conv3d(48, 48, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True)
        )

        self.decoder_3 = nn.Sequential(
            nn.Conv3d(64, 32, kernel_size=3, padding=1),
            nn.InstanceNorm3d(32),
            nn.LeakyReLU(inplace=True),

            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True),
            AtentionBlock(32),
            nn.Dropout3d(0.2),

            nn.Conv3d(32, 32, kernel_size=3, padding=1),
            nn.LeakyReLU(inplace=True)
        )

        self.last_layer = nn.Conv3d(32, 3, kernel_size=1)

    def forward(self, x):
        skip_connection_1, x = self.PC(x)         # 128x16, 64x48

        x = self.encoder_1(x)                     # 64x32
        skip_connection_2 = x                     # 64x32
        x = self.down_1(x)                   # 32x32 (zastąpione max_pooling)

        x = self.encoder_2(x)                     # 32x64
        skip_connection_3 = x                     # 32x64
        x = self.down_2(x)                   # 16x64 (zastąpione max_pooling)

        x = self.bottleneck(x)                    # 16x64

        x = self.upsampling(x)                    # 32x64
        x = torch.cat([x, skip_connection_3], dim=1)  # 32x128
        x = self.decoder_1(x)                     # 32x64

        x = self.upsampling(x)                        # 64x64
        x = torch.cat([x, skip_connection_2], dim=1)  # 64x96
        x = self.decoder_2(x)                     # 64x48

        x = self.upsampling(x)                          # 128x48
        x = torch.cat([x, skip_connection_1], dim=1)  # 128x64
        x = self.decoder_3(x)                     # 128x32

        x = self.last_layer(x)

        x = torch.sigmoid(x)

        return x


####################################################################################################################
# ##################################################################################################################
####################################################################################################################
# ##################################################################################################################
####################################################################################################################
# ##################################################################################################################


def metryki(pred, target, epsilon=1e-5):
    pred = (pred > 0.5).float()
    target = target.float()

    axes=(2,3,4)

    TP=(pred*target).sum(dim=axes)
    TN=((1-pred)*(1-target)).sum(dim=axes)
    FP=(pred*(1-target)).sum(dim=axes)
    FN=((1-pred)*target).sum(dim=axes)

    dice = (2.0 * TP + epsilon) / (2.0 * TP + FP + FN + epsilon)
    iou = (TP + epsilon) / (TP + FP + FN + epsilon)
    czulosc = (TP + epsilon) / (TP + FN + epsilon)
    swoistosc = (TN + epsilon) / (TN + FP + epsilon)

    return dice.mean().item(), iou.mean().item(), czulosc.mean().item(), swoistosc.mean().item()


if __name__ == '__main__':
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'urzadzenie: {device}')

    model = LATUPnet().to(device)
    criterion = DiceBCELoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    podzial = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'datasets', 'podzial')

    train_dataset = BratsDataset(os.path.join(podzial, 'train', 'pt'), mode='train')
    val_dataset = BratsDataset(os.path.join(podzial, 'val', 'pt'), mode='val')
    test_dataset = BratsDataset(os.path.join(podzial, 'test', 'pt'), mode='val')

    train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=2, shuffle=False, num_workers=0)

    best_loss = float('inf')

    epoche = 50

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=1e-3,
        epochs=epoche,
        steps_per_epoch=(len(train_loader) // 4) + 1
    )

    for i in range(epoche):
        start_epoki=time.time()

        model.train()
        train_loss = 0.0

        optimizer.zero_grad(set_to_none=True)
        for idx, (data, target) in enumerate(train_loader):
            data = data.to(device, non_blocking=True).float()
            target = target.to(device, non_blocking=True).float()

            pred = model(data)
            loss = criterion(pred, target)

            loss = loss / 4
            loss.backward()

            train_loss += loss.item() * 4

            if ((idx + 1) % 4 == 0) or ((idx + 1) == len(train_loader)):
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if idx == 0:
                start_time = time.time()

            if (idx + 1) % 10 == 0:
                end_time = time.time()
                print(f"Przetworzono {idx + 1} pacjentów | Czas: {(end_time - start_time):.1f} s")
                start_time = time.time()

        koniec_epoki=time.time()

        print(f"Epoka {i + 1}/{epoche} | Loss: {(train_loss / len(train_loader))} | Czas epoki: {koniec_epoki-start_epoki}")

        # Walidacja odbywa się tylko co 5 epok
        if (i + 1) % 5 == 0:
            model.eval()
            val_loss = 0.0
            dice, iou, czulosc, swoistosc = 0.0, 0.0, 0.0, 0.0

            with torch.no_grad():
                for data, target in val_loader:
                    data = data.to(device, non_blocking=True).float()
                    target = target.to(device, non_blocking=True).float()

                    pred = model(data)
                    loss = criterion(pred, target)
                    val_loss += loss.item()

                    pred = pred.detach().cpu()
                    target = target.cpu()
                    d, j, c, s = metryki(pred, target)

                    dice += d
                    iou += j
                    czulosc += c
                    swoistosc += s

            obecny_val_loss = val_loss / len(val_loader)
            print(f"Val_loss: {obecny_val_loss}")
            print(
                f"dice: {dice / len(val_loader)} | iou: {iou / len(val_loader)} | swoistosc: {swoistosc / len(val_loader)} | czulosc: {czulosc / len(val_loader)}")
            print("-" * 50)

            if obecny_val_loss < best_loss:
                best_loss = obecny_val_loss
                torch.save(model.state_dict(), 'najlepszy.pth')
                print(f"Zapisano nowe wagi na dysku (Błąd: {best_loss:.4f})")
        print("-" * 50)
