import os
import pandas as pd
import torch
from torch.utils.data import Dataset


class TimeSeriesDataset(Dataset):
    """
    A PyTorch Dataset for time series forecasting with configurable stride.

    Args:
        data_path (str): Path to the time series data file (e.g., CSV).
        input_seq_len (int): Number of time steps for the input sequence.
        output_seq_len (int): Number of time steps for the target sequence.
        stride (int): Number of time steps to move the window for each sample.
        transform (callable, optional): Optional transform to be applied on a sample.
    """
    def __init__(
        self,
        data_path: str,
        input_seq_len: int,
        output_seq_len: int,
        stride: int = 1,
        transform=None
    ):
        self.data_path = data_path
        self.input_seq_len = input_seq_len
        self.output_seq_len = output_seq_len
        self.stride = stride
        self.transform = transform

        # Load the data
        if not os.path.isfile(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        # Assume CSV with a datetime index or a column named 'timestamp'
        self.data = pd.read_csv(data_path, parse_dates=True, index_col=0)
        # Optionally select specific columns:
        # self.data = self.data[['value']]

        # Convert to numpy array of shape (num_timesteps, num_features)
        self.values = self.data.values.astype(float)
        self.num_timesteps = len(self.values)

    def __len__(self):
        """
        Number of samples based on stride:
        floor((num_timesteps - input_seq_len - output_seq_len) / stride) + 1
        """
        total = self.num_timesteps - self.input_seq_len - self.output_seq_len
        if total < 0:
            return 0
        return total // self.stride + 1

    def __getitem__(self, idx):
        """
        Returns a single sample of input/output sequences.

        Args:
            idx (int): Index of the sample.

        Returns:
            sample (dict): {
                'input': Tensor of shape (input_seq_len, num_features),
                'target': Tensor of shape (output_seq_len, num_features)
            }
        """
        if idx < 0 or idx >= self.__len__():
            raise IndexError(f"Index {idx} out of range")

        # Compute start based on stride
        start_x = idx * self.stride
        end_x = start_x + self.input_seq_len
        start_y = end_x
        end_y = start_y + self.output_seq_len

        # Slice the values
        x = self.values[start_x:end_x]
        y = self.values[start_y:end_y]

        # Convert to tensors
        x_tensor = torch.from_numpy(x).float()
        y_tensor = torch.from_numpy(y).float()

        sample = {'input': x_tensor, 'target': y_tensor}

        if self.transform:
            sample = self.transform(sample)

        return sample

if __name__ == "__main__":
    # Example usage
    dataset = TimeSeriesDataset(
        data_path='path/to/your/data.csv',
        input_seq_len=24,
        output_seq_len=12,
        stride=6
    )
    print(f"Total samples: {len(dataset)}")
    sample = dataset[0]
    print(f"Input shape: {sample['input'].shape}, Target shape: {sample['target'].shape}")
    
    loader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
