import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset as PTDataset
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from datasets import Dataset as HFDataset  # Hugging Face Dataset
import matplotlib.pyplot as plt
import sys
import os


class TimeSeriesDatasetPT(PTDataset):
    def __init__(
            self, 
            data_filename: str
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

        enc_parts = [
            TimeSeriesDatasetPT.cycle_encoder(pd.Series(df.index.hour, index=df.index), 24, 'hour'),
            TimeSeriesDatasetPT.cycle_encoder(pd.Series(df.index.dayofweek, index=df.index), 7, 'dow'),
            TimeSeriesDatasetPT.cycle_encoder(pd.Series(df.index.day, index=df.index), 31, 'dom'),      
            TimeSeriesDatasetPT.cycle_encoder(pd.Series(df.index.dayofyear, index=df.index), 366, 'doy'),      
            TimeSeriesDatasetPT.cycle_encoder(df.index.isocalendar().week.astype(int).rename('week'), 52, 'woy'), 
            TimeSeriesDatasetPT.cycle_encoder(pd.Series(df.index.month, index=df.index), 12, 'month'),
        ]
        df = df.join(pd.concat(enc_parts, axis=1))

        self.windows = self.create_windows(
            df_data=df, 
            input_feats_cols=['DAM', 'IDA1', 'IDA2', 'IDA3', 'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 
                              'dom_sin', 'dom_cos', 'doy_sin', 'doy_cos', 'woy_sin', 'woy_cos', 'month_sin', 'month_cos'],
            output_feats_cols=['DAM'],
            input_len=24, 
            output_len=24, 
            step=24,
        )
        if len(self.windows) == 2:
            x, y = self.windows
            self.X = torch.tensor(x, dtype=torch.float32)
            self.Y = torch.tensor(y, dtype=torch.float32)
            self.Todays = None
            # inspect shapes
            print(f"Input shape: {self.X.shape}, Output shape: {self.Y.shape}")
        elif len(self.windows) == 3:
            x, y, todays = self.windows
            self.X = torch.tensor(x, dtype=torch.float32)
            self.Y = torch.tensor(y, dtype=torch.float32)
            self.Todays = torch.tensor(todays, dtype=torch.float32)

    @staticmethod
    def cycle_encoder(series: pd.Series, period: int, name: str) -> pd.DataFrame:
        """ Encode cyclical features using sine and cosine transformations.

        Args:
            series (pd.Series): Series containing cyclical data (e.g., hours of the day).
            period (int): The period of the cycle (e.g., 24 for hours in a day).
            name (str): Base name for the new features.

        Returns:
            pd.DataFrame: DataFrame with sine and cosine encoded features.
        """
        s = pd.Series(series, index=series.index if isinstance(series, pd.Series) else None, name=name)
        return pd.DataFrame({
            f'{name}_sin': np.sin(2 * np.pi * s / period),
            f'{name}_cos': np.cos(2 * np.pi * s / period),
        }, index=s.index)

    def create_windows(
            self, 
            df_data: pd.DataFrame, 
            input_feats_cols: list[str], 
            output_feats_cols: list[str],
            input_len: int, 
            output_len: int, 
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
        windows = []
        if len(output_feats_cols) == 1:
            output_feats_cols = output_feats_cols[0]
            if (output_feats_cols == 'DAM'):
                input_feats = df_data[input_feats_cols].astype(float).dropna().to_numpy()
                output_feats = df_data[output_feats_cols].astype(float).dropna().to_numpy()
                inputs, outputs = [], []
                for i in range(0, input_feats.shape[0] - input_len - output_len + 1, step):
                    inputs.append(input_feats[i:i + input_len, :])
                    outputs.append(output_feats[i + input_len:i + input_len + output_len])
                windows = [np.array(inputs), np.array(outputs)]
            elif (output_feats_cols == 'IDA1') or (output_feats_cols == 'IDA2') or (output_feats_cols == 'IDA3'):
                dam_feats = df_data['DAM'].astype(float).dropna().to_numpy()
                ida1_feats = df_data['IDA1'].astype(float).dropna().to_numpy()
                ida2_feats = df_data['IDA2'].astype(float).dropna().to_numpy()
                ida3_feats = df_data['IDA3'].astype(float).dropna().to_numpy()
                if output_feats_cols == 'IDA1':
                    inputs, outputs, todays = [], [], []
                    for i in range(0, ida1_feats.shape[0] - input_len - output_len + 1, step):
                        inputs.append(np.hstack((dam_feats[i:i + input_len].reshape(-1, 1), 
                                                ida1_feats[i:i + input_len].reshape(-1, 1),
                                                ida2_feats[i:i + input_len].reshape(-1, 1),
                                                ida3_feats[i:i + input_len].reshape(-1, 1))))
                        outputs.append(ida1_feats[i + input_len:i + input_len + output_len])
                        todays.append(dam_feats[i + input_len:i + input_len + output_len])  
                elif output_feats_cols == 'IDA2':
                    inputs, outputs, todays = [], [], []
                    for i in range(0, ida2_feats.shape[0] - input_len - output_len + 1, step):
                        inputs.append(np.hstack((dam_feats[i:i + input_len].reshape(-1, 1), 
                                                ida1_feats[i:i + input_len].reshape(-1, 1),
                                                ida2_feats[i:i + input_len].reshape(-1, 1),
                                                ida3_feats[i:i + input_len].reshape(-1, 1))))
                        outputs.append(ida1_feats[i + input_len:i + input_len + output_len])
                        todays.append(np.hstack((dam_feats[i + input_len:i + input_len + output_len],
                                                ida1_feats[i + input_len:i + input_len + output_len]))) 
                elif output_feats_cols == 'IDA3':
                    inputs, outputs, todays = [], [], []
                    for i in range(0, ida3_feats.shape[0] - input_len - output_len + 1, step):
                        inputs.append(np.hstack((dam_feats[i:i + input_len].reshape(-1, 1), 
                                                ida1_feats[i:i + input_len].reshape(-1, 1),
                                                ida2_feats[i:i + input_len].reshape(-1, 1),
                                                ida3_feats[i:i + input_len].reshape(-1, 1))))
                        outputs.append(ida1_feats[i + input_len:i + input_len + output_len])
                        todays.append(np.hstack((dam_feats[i + input_len:i + input_len + output_len],
                                                ida1_feats[i + input_len:i + input_len + output_len],
                                                ida2_feats[i + input_len:i + input_len + output_len]))) 
                windows = [np.array(inputs), np.array(outputs), np.array(todays)]
        return windows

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
        if self.Todays is None:
            return self.X[idx], self.Y[idx]
        else:
            return self.X[idx], self.Y[idx], self.Todays[idx]

if __name__ == "__main__":
    cwd = os.getcwd()
    parent_dir = os.path.dirname(cwd)
    file_path = os.path.join(parent_dir, 'assets', 'datasets', 'forecasts_new.xlsx')
    img_path = os.path.join(parent_dir, 'plots', 'test11.png')
    print(img_path)
    dataset = TimeSeriesDatasetPT(data_filename=file_path)
    x_0, y_0 = dataset[0]
    x_1, y_1 = dataset[1]
    dam_values_0 = x_0[:,0].numpy()
    
    for i in range(24):
        print(dam_values_0[i])
    exit()

    plt.figure(figsize=(12, 6))
    plt.plot(range(24), x_0[:,0].numpy(), label='Input (Past Values)', color='blue')
    plt.plot(range(24, 48), y_0.numpy(), label='Target (Future Values)', color='orange')   
    plt.plot(range(24), x_1[:,0].numpy(), label='Input Next (Past Values)', color='green', linestyle='--') 
    plt.title('Sample Time Series Data')
    plt.xlabel('Time Steps')
    plt.ylabel('Energy Market Price')
    plt.legend()
    plt.savefig(img_path)
    plt.show()