import pandas as pd
import torch
from torch.utils.data import Dataset

COFFEE_X_COLS = ["coffee_name_enum", "dow_enum", "time_of_day_enum"]
COFFEE_Y_COL = "money"


class CoffeeDataset(Dataset):
    def __init__(self, csv_file):
        df = pd.read_csv(csv_file)
        self.X = df[COFFEE_X_COLS].values.astype(float)
        self.y = df[COFFEE_Y_COL].values.astype(float).reshape(-1, 1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return (
            torch.tensor(self.X[idx], dtype=torch.float32),
            torch.tensor(self.y[idx], dtype=torch.float32),
        )
