import torch
import torch.nn as nn
from torchinfo import summary

class LSTMModel(nn.Module):
    def __init__(
            self, 
            input_size: int = 1, 
            hidden_size: int = 64, 
            num_layers: int = 1, 
            output_size: int = 24, 
            dropout: float = 0.2
            ):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(hidden_size, output_size)
        self.reset_parameters()

    def reset_parameters(self):
        for name, param in self.lstm.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        out, _ = self.lstm(x)      
        out = out[:, -1, :]       
        out = self.dropout(out)
        out = self.fc(out)         
        return out

if __name__ == "__main__":
    # LSTM expected input shape: (batch_size, seq_length, input_size)
    model = LSTMModel(input_size=1, hidden_size=64, num_layers=2, output_size=24, dropout=0.2)
    # batch_first=True → input is (B, T, F)
    summary(
        model,
        input_size=(16, 24, 1),   # (batch=16, seq_len=24, features=1)
        dtypes=[torch.float],
        col_names=("input_size", "output_size", "num_params", "kernel_size"),
        row_settings=("var_names",)
    )
