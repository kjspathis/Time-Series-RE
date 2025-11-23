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
        data_filename: str, 
        data_type: str,
        x_len: int, 
        y_len: int, 
        step: int = 24,
        transform: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
    """ Create input-output pairs from time series data.

    Args:
        data_filename (str): Path to the data file (Excel or CSV).
        data_type (str): Column name to be used as the time series.
        x_len (int): Length of input sequence.
        y_len (int): Length of output sequence.
        step (int, optional): Step size for moving the window. Defaults to 24.
        transform (bool, optional): Whether to normalize the data. Defaults to True.

    Raises:
        ValueError: _description_

    Returns:
        tuple[np.ndarray, np.ndarray]: _description_
    """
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
            data_filename: str, 
            x_feats_cols: list[str], 
            y_feats_cols: list[str],
            x_len: int, 
            y_len: int, 
            transform: bool = False,
            choose_flatten: bool = False
        ):
        """ Initialize the TimeSeriesDatasetPT.

        Args:
            data_filename (str): Path to the data file (Excel or CSV).
            x_len (int): Length of input sequence.
            y_len (int): Length of output sequence.
            transform (bool, optional): Whether to normalize the data. Defaults to False.
            choose_flatten (bool, optional): Whether to flatten the series. Defaults to False.
        """
        if data_filename.endswith('.xlsx'):
            df = pd.read_excel(data_filename, engine='openpyxl')
        elif data_filename.endswith('.csv'):
            df = pd.read_csv(data_filename)
        else:
            raise ValueError("Unsupported file format. Please provide a .xlsx or .csv file.")
        
        df['DateTime'] = pd.to_datetime(df['DateTime'])
        df.set_index('DateTime', inplace=True)
        
        x_feats = df[x_feats_cols].astype(float).dropna().to_numpy()
        y_feats = df[y_feats_cols].astype(float).dropna().to_numpy()

        df['DAM'] = df['DAM'].abs()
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

    def create_windows(
            self, 
            data: pd.DataFrame, 
            x_len: int, 
            y_len: int, 
            step: int = 24,
        ) -> tuple[np.ndarray, np.ndarray]:
        """ Create input-output windows from the time series data.

        Args:
            data (pd.DataFrame): Time series data.
            x_len (int): Length of input sequence.
            y_len (int): Length of output sequence.

        Returns:
            tuple[np.ndarray, np.ndarray]: Input sequences and corresponding targets.
        """
        x, y = [], []
        for i in range(0, len(data) - x_len - y_len + 1, step):
            x.append(data[i:i + x_len])
            y.append(data[i + x_len:i + x_len + y_len])
        return np.array(x), np.array(y)

    def __len__(self) -> int:
        """ Defines the total length the dataset.

        Returns:
            int: Number of samples.
        """
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """ Retrieves a sample from the dataset.

        Args:
            idx (int): Index of the sample to retrieve.

        Returns:
            tuple[torch.Tensor, torch.Tensor]: Input features and target values.
        """
        return self.X[idx], self.Y[idx]
    

class TimeSeriesDatasetHF:
    def __init__(
            self, 
            data_filename: str, 
            x_len: int, 
            y_len: int, 
            transform: bool = True
        ):
        """ Initialize the TimeSeriesDatasetHF.

        Args:
            data_filename (str): Path to the data file (Excel).
            x_len (int): The length of input sequence.
            y_len (int): The length of output sequence.
            transform (bool, optional): Whether to normalize the data. Defaults to True.
        """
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

    def create_windows(
            self, 
            data: pd.DataFrame, 
            x_len: int, 
            y_len: int, 
            step: int = 24,
        ) -> tuple[np.ndarray, np.ndarray]:
        """ Create input-output windows from the time series data.

        Args:
            data (pd.DataFrame): Time series data.
            x_len (int): Length of input sequence.
            y_len (int): Length of output sequence.

        Returns:
            tuple[np.ndarray, np.ndarray]: Input sequences and corresponding targets.
        """
        x, y = [], []
        for i in range(0, len(data) - x_len - y_len + 1, step):
            x.append(data[i:i + x_len])
            y.append(data[i + x_len:i + x_len + y_len])
        return np.array(x), np.array(y)

    def to_hf_dataset(self) -> HFDataset:
        """ Convert the dataset to a Hugging Face Dataset.

        Returns:
            HFDataset: Hugging Face Dataset object.
        """
        return HFDataset.from_dict({
            "past_values": self.X.tolist(),
            "future_values": self.Y.tolist()
        })

    
if __name__ == "__main__":
    # Example usage
    # file_path = "/Time-Series-RE/assets/datasets/samples/Rener/All_Markets_merged.xlsx"
    # file_path = "/Users/kspathis/Documents/vs_code_space/R-E/Time-Series-RE/assets/datasets/All_Markets_merged.xlsx"
    
    cwd = os.getcwd()
    parent_dir = os.path.dirname(cwd)
    file_path = os.path.join(parent_dir, 'assets', 'datasets', 'forecasts_new.xlsx')
    
    dataset = TimeSeriesDatasetPT(
        data_filename=file_path,
        x_feats_cols=['DAM', 'IDA1', 'IDA2'],
        y_feats_cols=['DAM'],
        x_len=24,
        y_len=24
    )

    sample_0 = dataset[0]
    x_0, y_0 = sample_0
    print(f"Sample 0: x={x_0.shape}, y={y_0.shape}")
    x_0, y_0 = x_0.flatten(), y_0.flatten()
    print(f"Sample 0: x={x_0.shape}, y={y_0.shape}")
    plt.figure(figsize=(12, 6))
    plt.plot(range(24), x_0.numpy(), label='Input (Past Values)', color='blue')
    plt.plot(range(24, 48), y_0.numpy(), label='Target (Future Values)', color='orange')    
    plt.title('Sample Time Series Data')
    plt.xlabel('Time Steps')
    plt.ylabel('Energy Market Price')
    plt.legend()
    plt.savefig('/Time-Series-RE/plots/sample_time_series_plot.png')
    plt.show()
