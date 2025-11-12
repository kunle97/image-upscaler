import torch
from torch import nn, optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
from PIL import Image
import glob, os
from tqdm import tqdm
from model import SRCNN

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

class ImageDataset(Dataset):
    def __init__(self, hr_dir):
        self.hr_images = sorted(glob.glob(os.path.join(hr_dir, "*.png")))
        self.to_tensor = transforms.ToTensor()

    def __len__(self):
        return len(self.hr_images)

    def __getitem__(self, idx):
        hr = Image.open(self.hr_images[idx]).convert("RGB")
        # Generate low-res version
        lr = hr.resize((hr.width // 2, hr.height // 2), Image.BICUBIC)
        lr = lr.resize((hr.width, hr.height), Image.BICUBIC)
        return self.to_tensor(lr), self.to_tensor(hr)

def train():
    dataset = ImageDataset("data/train")
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True)

    model = SRCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(5):
        loop = tqdm(dataloader, leave=False)
        for lr, hr in loop:
            lr, hr = lr.to(device), hr.to(device)
            sr = model(lr)
            loss = criterion(sr, hr)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loop.set_description(f"Epoch {epoch+1}")
            loop.set_postfix(loss=loss.item())

    torch.save(model.state_dict(), "srcnn_model.pt")
    print("✅ Model saved as srcnn_model.pt")

if __name__ == "__main__":
    train()
