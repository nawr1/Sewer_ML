import cv2
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

NON_LABEL_COLS = {"Filename", "WaterLevel", "ND", "Defect"}
MEAN = [0.475, 0.406, 0.333]
STD = [0.230, 0.200, 0.170]

class SewerDataset(Dataset):
    def __init__(self, csv_file, img_dir, train = True, binary = False):
        if isinstance(csv_file, pd.DataFrame):
            self.df = csv_file.reset_index(drop = True)
        else :
            self.df = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        if binary:
            self.label_cols = ["Defect"]
        else:
            self.label_cols = [label for label in self.df.columns if label not in NON_LABEL_COLS]
        if train:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.RandomHorizontalFlip(p = 0.5),
                transforms.RandomRotation(degrees=10),
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.05, 0.05)),
                transforms.ToTensor(),
                transforms.Normalize(mean = MEAN, std = STD)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean = MEAN, std = STD),
            ])

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, id):
        row = self.df.iloc[id]
        filename = row["Filename"]
        img_path = self.img_dir / filename

        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError (f"Non existent image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = self.transform(image)
        labels = torch.tensor(row[self.label_cols].values.astype("float32"))
        return image, labels
    
    def class_weights(self):
        n = len(self.df)
        weights = []
        for col in self.label_cols:
            n_c = max(self.df[col].sum(), 1)
            w = (n - n_c) / n_c
            weights.append(w)
        return torch.tensor(weights, dtype = torch.float32)
    
if __name__ == "__main__":
    dataset = SewerDataset("data/filter/SewerMl_Train_filter.csv", "data/images")  
    print("Total of images : ", len(dataset))
    image, labels = dataset[0]
    print("Image shape :", image.shape)
    print("Labels : ", labels)
    loader = DataLoader(dataset, batch_size = 32, shuffle = True)
    for images, labels in loader:
        print("Batch images: ", images.shape)
        print("Batch labels: ", labels.shape)
        break
