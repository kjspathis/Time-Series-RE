import os
import pandas as pd
import torch
from torch.utils.data import Dataset
from nyisotoolkit import NYISOData, NYISOStat, NYISOVis

class NYISODataset(Dataset):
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
        data_path: str = 'lbmp_dam_h',
        input_seq_len: int = 24,
        output_seq_len: int = 24,
        stride: int = 24,
        transform: bool = None
    ):
        self.data_path = data_path
        self.input_seq_len = input_seq_len
        self.output_seq_len = output_seq_len
        self.stride = stride
        self.transform = transform

        self.data = self.__get_data__()

        # Convert to numpy array of shape (num_timesteps, num_features)
        self.values = self.data.values.astype(float)
        self.num_timesteps = len(self.values)

    def __get_data__(self):
        """
        Returns the loaded data as a numpy array.
        """
        df = NYISOData(dataset=self.data_path, year='2019').df # year argument in local time, but returns dataset in UTC

        #If you need to work with data in local time, then convert time zone
        df = df.tz_convert('US/Eastern')
        nyc_prices = df[('LBMP ($/MWHr)', 'N.Y.C.')]

        #nyc_prices_values = nyc_prices.values
        #return nyc_prices_values

        return nyc_prices
    
    def __len__(self):
        """
        Number of samples based on stride:
        floor((num_timesteps - input_seq_len - output_seq_len) / stride) + 1
        """
        total = self.num_timesteps - self.input_seq_len - self.output_seq_len
        if total < 0:
            return 0
        return total // self.stride + 1

    def __getitem__(self, idx: int) -> dict:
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

        sample = {'inputs': x_tensor, 'targets': y_tensor}

        if self.transform:
            sample = self.transform(sample)

        return sample

if __name__ == "__main__":
    # Example usage
    nyiso_dataset = NYISODataset(
        data_path='lbmp_dam_h',
        input_seq_len=24,
        output_seq_len=24,
        stride=24
    )
    print(f"Total samples: {len(nyiso_dataset)}")
    sample = nyiso_dataset[0]
    print(f"Input shape: {sample['input'].shape}, Target shape: {sample['target'].shape}")
    
    nyiso_dataloader = torch.utils.data.DataLoader(nyiso_dataset, batch_size=32, shuffle=False)
    i = 0
    for batch in nyiso_dataloader:
        print(f"Batch input shape: {batch['input'].shape}, Batch target shape: {batch['target'].shape}")
        i += 1
        if i == 3:
            break
        
#     try:
#     from nyisotoolkit import NYISOData, NYISOStat, NYISOVis
#     from dataloaders.load_nyiso import NYISODataset
# except ImportError:
#     NYISOData = None
#     NYISOStat = None
#     NYISOVis = None
    