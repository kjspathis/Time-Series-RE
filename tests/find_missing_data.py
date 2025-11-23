import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset as PTDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from datasets import Dataset as HFDataset  # Hugging Face Dataset
import matplotlib.pyplot as plt
import sys
import os

# Set random seed for reproducibility
seed_value = 42
np.random.seed(seed_value)
torch.manual_seed(seed_value)
# Create a dedicated generator for random_split
generator = torch.Generator().manual_seed(seed_value)

is_cuda = torch.cuda.is_available()
print(torch.cuda.device_count())

if is_cuda:
    device = torch.device("cuda")
    print("GPU is available")
else:
    device = torch.device("cpu")
    print("GPU not available, CPU used")
print(device)

def timeseries_np(
        data_filename, 
        data_type,
        x_len, 
        y_len, 
        step=24,
        transform=True
    ):
    
    if data_filename.endswith('.xlsx'):
        df = pd.read_excel(data_filename, engine='openpyxl')
    elif data_filename.endswith('.csv'):
        df = pd.read_csv(data_filename)
    else:
        raise ValueError("Unsupported file format. Please provide a .xlsx or .csv file.")

    series = df[data_type].astype(float).dropna().to_numpy()

    Xs, Ys = [], []
    for i in range(0, len(series) - x_len - y_len + 1, step):
        Xs.append(series[i:i + x_len])                  
        Ys.append(series[i + x_len:i + x_len + y_len])  

    Xs, Ys = np.array(Xs), np.array(Ys)

    if transform:
        scaler = MinMaxScaler()
        num_samples, x_length = Xs.shape
        Xs = scaler.fit_transform(Xs.reshape(-1, 1)).reshape(num_samples, x_length)
        Ys = scaler.transform(Ys.reshape(-1, 1)).reshape(num_samples, y_len)
    
    return Xs, Ys

class TimeSeriesDatasetPT(PTDataset):
    def __init__(
            self, 
            data_filename, 
            x_len, 
            y_len, 
            transform=True,
            choose_flatten=False
        ):
        
        # df = pd.read_excel(data_filename, engine='openpyxl')
        if data_filename.endswith('.xlsx'):
            df = pd.read_excel(data_filename, engine='openpyxl')
        elif data_filename.endswith('.csv'):
            df = pd.read_csv(data_filename)
        else:
            raise ValueError("Unsupported file format. Please provide a .xlsx or .csv file.")

        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df.set_index('DateTime', inplace=True)

        # Make negative values positive
        df['DAM'] = df['DAM'].abs()

        # Select column and normalize
        series = df['DAM'].values.reshape(-1, 1)
        if transform:
            # self.scaler = StandardScaler()
            self.scaler = MinMaxScaler()
            series = self.scaler.fit_transform(series)
        
        # flatten() --> to convert (batch_size, n_length, 1) array to (batch_size, n_length)
        if choose_flatten:
            series = series.flatten()

        # Create windows
        x, y = self.create_windows(series, x_len, y_len)

        # reshape y to be 2D
        y = y.reshape(y.shape[0], -1)

        self.X = torch.tensor(x, dtype=torch.float32)
        self.Y = torch.tensor(y, dtype=torch.float32)

    def create_windows(self, data, x_len, y_len):
        x, y = [], []
        for i in range(len(data) - x_len - y_len + 1):
            x.append(data[i:i + x_len])
            y.append(data[i + x_len:i + x_len + y_len])
        return np.array(x), np.array(y)

    def sliding_windows(self, data, seq_length):
        x = []
        y = []

        for i in range(len(data)-seq_length-1):
            _x = data[i:(i+seq_length)]
            _y = data[i+seq_length]
            x.append(_x)
            y.append(_y)

        return np.array(x),np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        """
        Returns:
            x (torch.Tensor): input sequence of shape (x_len,)
            y (torch.Tensor): target sequence of shape (y_len,)
        """
        return self.X[idx], self.Y[idx]
    
class TimeSeriesDatasetHF:
    def __init__(
            self, 
            data_filename, 
            x_len, 
            y_len, 
            transform=True
        ):
        df = pd.read_excel(data_filename, engine='openpyxl')
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df.set_index('DateTime', inplace=True)

        series = df['DAM'].values.reshape(-1, 1)
        if transform:
            self.scaler = StandardScaler()
            series = self.scaler.fit_transform(series).flatten()
        else:
            self.scaler = None
            series = series.flatten()

        self.X, self.Y = self.create_windows(series, x_len, y_len)

    def create_windows(self, data, x_len, y_len):
        x, y = [], []
        for i in range(len(data) - x_len - y_len + 1):
            x.append(data[i:i + x_len])
            y.append(data[i + x_len:i + x_len + y_len])
        return np.array(x), np.array(y)

    def to_hf_dataset(self):
        return HFDataset.from_dict({
            "past_values": self.X.tolist(),
            "future_values": self.Y.tolist()
        })

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    if current_dir.endswith('Time-Series-RE/tests'):
        current_dir = os.path.dirname(current_dir)
        dataset_dir = os.path.join(current_dir, 'assets', 'datasets')
        data_filename = os.path.join(dataset_dir, 'All_Markets_merged.xlsx')

    # PyTorch Dataset
    pt_dataset = TimeSeriesDatasetPT(
        data_filename=data_filename, 
        x_len=24, 
        y_len=24, 
        transform=True,
        choose_flatten=True
    )
    print("PyTorch Dataset:")
    print("X shape:", pt_dataset.X.shape)  # (num_windows, x_len)
    print("Y shape:", pt_dataset.Y.shape)  # (num_windows, y_len)


###############################################
###############################################

# # Check for missing values
# null_in_dam = df['DAM'].isnull().values.sum()
# print(f"Number of missing values in 'DAM' column: {null_in_dam}")

# # Show which timestamps have missing values:
# null_rows = df[df['DAM'].isnull()]
# print(f"Rows where DAM is missing: {null_rows}")

# # Check for NaN values
# nan_in_dam = df['DAM'].isna().values.sum()
# print(f"Number of NaN values in 'DAM' column: {nan_in_dam}")

# # Show which timestamps have NaN:
# nan_rows = df[df['DAM'].isna()]
# print(f"Rows where DAM is NaN: {nan_rows}")

# # Count how many negative values there are:
# neg_in_dam = (df['DAM'] < 0).sum()
# print(f"Number of negative DAM values: {neg_in_dam}")

# # Show which timestamps have DAM < 0:
# neg_rows = df[df['DAM'] < 0]
# print(f"Rows where DAM is negative: {neg_rows}")

# # Make negative values positive
# df['DAM'] = df['DAM'].abs()
# neg_rows = df[df['DAM'] < 0]
# print(f"Rows where DAM is negative: {neg_rows}")