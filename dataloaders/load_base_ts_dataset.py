import pandas as pd
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    def __init__(
            self, 
            data_filename, 
            x_len, 
            y_len
        ):
        
        df = pd.read_excel(data_filename, engine='openpyxl')
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df.set_index('DateTime', inplace=True)
        data = df['DAM'].values 
        
        self.data = torch.tensor(data, dtype=torch.float32)
        self.x_len = x_len
        self.y_len = y_len

    def __len__(self):
        return len(self.data) - self.x_len - self.y_len + 1

    def __getitem__(self, idx):
        x = self.data[idx : idx + self.x_len]
        y = self.data[idx + self.x_len : idx + self.x_len + self.y_len]
        return x, y
    
if __name__ == "__main__":
    # Example usage
    dataset = TimeSeriesDataset(
        data_filename='dam_prices.xlsx',
        x_len=24,
        y_len=24
    )
    
    for i in range(len(dataset)):
        x, y = dataset[i]
        print(f"Sample {i}: x={x}, y={y}")
        if i >= 2:
            break
    