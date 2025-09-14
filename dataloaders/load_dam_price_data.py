import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset as PTDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from datasets import Dataset as HFDataset  # Hugging Face Dataset
import matplotlib.pyplot as plt
import sys
import os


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
            transform=False,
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


# class TimeSeriesDataset:
#     def __init__(self, data_filename, x_len, y_len):
#         # Load and preprocess
#         df = pd.read_excel(data_filename, engine='openpyxl')
#         df['DateTime'] = pd.to_datetime(df['DateTime'])
#         df.set_index('DateTime', inplace=True)
        
#         series = df['DAM'].values.reshape(-1, 1)

#         # Normalize
#         self.scaler = StandardScaler()
#         normalized_series = self.scaler.fit_transform(series).flatten()

#         # Create windows
#         self.X, self.Y = self._create_windows(normalized_series, x_len, y_len)

#     def _create_windows(self, data, x_len, y_len):
#         x, y = [], []
#         for i in range(len(data) - x_len - y_len + 1):
#             x.append(data[i:i + x_len])
#             y.append(data[i + x_len:i + x_len + y_len])
#         return np.array(x), np.array(y)

#     def to_huggingface(self):
#         return HFDataset.from_dict({
#             "past_values": self.X.tolist(),
#             "future_values": self.Y.tolist()
#         })

#     def to_tensor_dataset(self):
#         return torch.utils.data.TensorDataset(
#             torch.tensor(self.X, dtype=torch.float32),
#             torch.tensor(self.Y, dtype=torch.float32)
#         )

    
if __name__ == "__main__":
    # Example usage
    # file_path = "/Time-Series-RE/assets/datasets/samples/Rener/All_Markets_merged.xlsx"
    file_path = "/Users/kspathis/Documents/vs_code_space/R-E/Time-Series-RE/assets/datasets/All_Markets_merged.xlsx"
    dataset = TimeSeriesDatasetPT(
        data_filename=file_path,
        x_len=24,
        y_len=24
    )

    # plot some samples
    sample_0 = dataset[0]
    x_0, y_0 = sample_0
    print(f"Sample 0: x={x_0.shape}, y={y_0.shape}")
    x_0, y_0 = x_0.flatten(), y_0.flatten()
    print(f"Sample 0: x={x_0.shape}, y={y_0.shape}")
    # print(f"Sample 0: x={x_0}, y={y_0}")
    plt.figure(figsize=(12, 6))
    plt.plot(range(24), x_0.numpy(), label='Input (Past Values)', color='blue')
    plt.plot(range(24, 48), y_0.numpy(), label='Target (Future Values)', color='orange')    
    plt.title('Sample Time Series Data')
    plt.xlabel('Time Steps')
    plt.ylabel('Energy Market Price')
    plt.legend()
    plt.savefig('/Time-Series-RE/plots/sample_time_series_plot.png')
    plt.show()


    # hf_dataset = dataset.to_huggingface()

    # tensor_dataset = dataset.to_tensor_dataset()
    # for i in range(len(tensor_dataset)):
    #     x, y = tensor_dataset[i]
    #     print(f"Sample {i}: x={x}, y={y}")
    #     if i >= 2:
    #         break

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
