import cv2
import pandas as pd
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader

class SewerDataset(Dataset):
    def __init__(self, csv_file, img_dir):
        self.df = pd.read_csv(csv_file)
        self.img_dir = Path(img_dir)
        self.label_cols = [label for label in self.df.columns if label != "Filename"]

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
        image = cv2.resize(image, (224, 224))
        image = image.astype("float32") / 255.0
        image = torch.from_numpy(image.transpose(2, 0, 1))
        labels = torch.tensor(row[self.label_cols].values.astype("float32"))
        return image, labels
    
if __name__ == "__main__":
    dataset = SewerDataset("data/filter/SewerMl_Train_filter.csv", "data/images")  
    print("Total of images : ", len(dataset))
    image, labels = dataset[0]
    print("Image shape :", image.shape)
    print("Labels : ", labels)
    loader = DataLoader(dataset, batch_size = 32, shuffle = True)
    for images, labels in loader:
        print("Batch images: ", image.shape)
        print("Batch labels: ", labels.shape)
        break
