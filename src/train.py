import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.dataset import SegmentationDataset
from src.loss import BCEDiceLoss


def train_model(model, image_dir, mask_dir, epochs=3, batch_size=2):
    dataset = SegmentationDataset(image_dir, mask_dir)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = BCEDiceLoss()

    device = torch.device("cpu")
    model.to(device)

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, masks in tqdm(loader):
            images, masks = images.to(device), masks.to(device)

            outputs = model(images)[0]
            outputs = torch.sigmoid(outputs)

            loss = criterion(outputs, masks)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader)}")

    import os
    os.makedirs("models", exist_ok=True)

    torch.save(model.state_dict(), "models/u2net.pth")
    print("✅ Model saved!")