from datasets import Dataset as HFDataset  # Hugging Face Dataset
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import sys
import torch
from torch.utils.data import Dataset as PTDataset


class TimeSeriesDatasetPT(PTDataset):
    """
    A PyTorch Dataset for time series data. Expects an already-processed 
    (and scaled, if applicable) 1D or 2D NumPy array of the time series.
    """
    def __init__(
            self, 
            series_data: np.ndarray, 
            x_len: int, 
            y_len: int,
            x_feat_indices: list[int],
            y_feat_indices: list[int],
            step: int = 24, 
        ):
        # Ensure the series is 2D (samples, features) if it's not already
        if series_data.ndim == 1:
            series_data = series_data.reshape(-1, 1)

        # Create windows
        x, y = self.create_windows(
            series_data,
            x_len,
            y_len,
            x_feat_indices=x_feat_indices,
            y_feat_indices=y_feat_indices,
            step=step,
        )
        
        # print(f"Created samples with input shape {x.shape} and output shape {y.shape}.")
        
        self.X = torch.tensor(x, dtype=torch.float32)
        self.Y = torch.tensor(y, dtype=torch.float32)

        self.Y = self.Y.squeeze(-1) if self.Y.shape[-1] == 1 else self.Y

    def create_windows(
            self, 
            data: np.ndarray, 
            x_len: int, 
            y_len: int, 
            x_feat_indices: list[int],
            y_feat_indices: list[int],
            step: int = 24, # Use the step provided in __init__
        ) -> tuple[np.ndarray, np.ndarray]:
        """ Create input-output windows from the time series data. """
        data_len = data.shape[0]
        x, y = [], []
        for i in range(0, data_len - x_len - y_len + 1, step):
            x.append(data[i:i + x_len, x_feat_indices])
            y.append(data[i + x_len:i + x_len + y_len, y_feat_indices])     
        return np.array(x), np.array(y)

    def __len__(self) -> int:
        """ Defines the total length the dataset. """
        return len(self.X)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """ Retrieves a sample from the dataset. """
        return self.X[idx], self.Y[idx]

def get_feat_indices(all_cols: list[str], target_cols: list[str]) -> list[int]:
    """
    Returns the indices of the features in target_cols relative to all_cols.
    """
    return [all_cols.index(col) for col in target_cols if col in all_cols]
    
def process_and_split_data(
        data_filename: str, 
        x_feats_cols: list[str], 
        y_feats_cols: list[str],
        x_len: int, 
        y_len: int, 
        transform_type: str, 
        train_ratio: float, 
        valid_ratio: float,
        step: int = 24,
    ):
    """
    Handles file loading, data cleaning, scaling (fit only on train), 
    and splitting into train, valid, and test datasets.
    """
    feats_cols = np.unique(x_feats_cols + y_feats_cols).tolist()

    ## 1. Data Loading and Cleaning
    print("Loading data...")
    if data_filename.endswith('.xlsx'):
        df = pd.read_excel(data_filename, engine='openpyxl')
    elif data_filename.endswith('.csv'):
        df = pd.read_csv(data_filename)
    else:
        raise ValueError("Unsupported file format.")

    # Using 'DAM' as the target series, as in your original code
    # Assuming 'DateTime' exists and features are already filtered/cleaned
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df.set_index('DateTime', inplace=True)
    
    # Select the input and output features
    series = df[feats_cols].astype(float).dropna().to_numpy()

    ## 2. Split the RAW data *BEFORE* scaling or windowing
    n_total = series.shape[0]
    n_train = int(n_total * train_ratio)
    n_valid = int(n_total * valid_ratio)
    
    # Split the raw NumPy array into three segments
    train_series_raw = series[:n_train, :]
    valid_series_raw = series[n_train:n_train + n_valid, :]
    test_series_raw  = series[n_train + n_valid:, :]
    
    print(f"Total series length: {n_total}")
    print(f"Train set length: {len(train_series_raw)}")
    print(f"Valid set length: {len(valid_series_raw)}")
    print(f"Test set length: {len(test_series_raw)}")

    ## 3. Fit and Transform (The key step to avoid leakage)
    if transform_type == "minmax":
        scaler = MinMaxScaler()
    elif transform_type == "standard":
        scaler = StandardScaler()
    else:
        print("No transformation applied.")
        train_series_scaled = train_series_raw
        valid_series_scaled = valid_series_raw
        test_series_scaled  = test_series_raw
        # If you needed to return the scaler for later inverse transform, you would handle that here.
        
    if transform_type in ["minmax", "standard"]:
        print(f"Fitting {transform_type} scaler on TRAINING data only...")
        train_series_scaled = scaler.fit_transform(train_series_raw)
        valid_series_scaled = scaler.transform(valid_series_raw)
        test_series_scaled  = scaler.transform(test_series_raw)

    x_input_indices = get_feat_indices(feats_cols, x_feats_cols)
    y_target_indices = get_feat_indices(feats_cols, y_feats_cols)
    print(f"Features used for X (input): {x_feats_cols} (Indices in full array: {x_input_indices})")
    print(f"Features used for Y (target): {y_feats_cols} (Indices in full array: {y_target_indices})")
    
    ## 4. Create TimeSeriesDatasetPT instances
    train_ds_pt = TimeSeriesDatasetPT(
        train_series_scaled,
        x_len,
        y_len,
        x_feat_indices=x_input_indices,
        y_feat_indices=y_target_indices,
        step=step,
    )
    valid_ds_pt = TimeSeriesDatasetPT(
        valid_series_scaled,
        x_len,
        y_len,
        x_feat_indices=x_input_indices,
        y_feat_indices=y_target_indices,
        step=step,
    )
    test_ds_pt  = TimeSeriesDatasetPT(
        test_series_scaled,
        x_len,
        y_len,
        x_feat_indices=x_input_indices,
        y_feat_indices=y_target_indices,
        step=step,
    )

    return train_ds_pt, valid_ds_pt, test_ds_pt, scaler 
    
if __name__ == "__main__":  
    # --- Execution Example ---
    from torch.utils.data import DataLoader
    
    # --- Configuration Parameters (Example values) ---
    X_LEN = 7 * 24 # Example: 7 days of hourly data (168)
    Y_LEN = 24     # Example: Predict the next 24 hours
    TRANSFORM_TYPE = "minmax" 
    CHOOSE_FLATTEN = False
    TRAIN_RATIO = 0.7
    VALID_RATIO = 0.2
    BATCH_SIZE = 32
    # --------------------------------------------------
    
    cwd = os.getcwd()
    parent_dir = os.path.dirname(cwd)
    DATA_FILENAME = os.path.join(parent_dir, 'assets', 'datasets', 'forecasts_new.xlsx')
    
    # 1. Get the datasets and the fitted scaler
    train_ds_pt, valid_ds_pt, test_ds_pt, fitted_scaler = process_and_split_data(
        data_filename=DATA_FILENAME, 
        x_feats_cols=['DAM', 'IDA1', 'IDA2'],
        y_feats_cols=['DAM'], 
        x_len=X_LEN, 
        y_len=Y_LEN, 
        transform_type=TRANSFORM_TYPE, 
        train_ratio=TRAIN_RATIO, 
        valid_ratio=VALID_RATIO
    )

    # 2. Create the data loaders
    train_loader_pt = DataLoader(train_ds_pt, batch_size=BATCH_SIZE, shuffle=True) # Shuffle training set
    valid_loader_pt = DataLoader(valid_ds_pt, batch_size=BATCH_SIZE, shuffle=False)
    test_loader_pt  = DataLoader(test_ds_pt, batch_size=BATCH_SIZE, shuffle=False)

    print(f"Train Dataset Samples: {len(train_ds_pt)}")
    print(f"Validation Dataset Samples: {len(valid_ds_pt)}")
    print(f"Test Dataset Samples: {len(test_ds_pt)}")

    # check one batch
    for X_batch, Y_batch in train_loader_pt:
        print(f"X batch shape: {X_batch.shape}")
        print(f"Y batch shape: {Y_batch.shape}")
        break
