import torch
import torch.nn as nn
from torch.autograd import Variable


class LSTM(nn.Module):
    def __init__(
            self, 
            input_size, 
            hidden_size, 
            num_layers, 
            output_size
        ):
        super(LSTM, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        
        out, _ = self.lstm(x, (h0, c0))
        out = self.fc(out[:, -1, :])
        return out

if __name__ == "__main__":
    model = LSTM(input_size=1, output_size=24, hidden_size=64, num_layers=2)
    sample_input = torch.randn(16, 24, 1)  
    output = model(sample_input)
    print(output.shape)  


###################################################################################

# class LSTM(nn.Module):

#     def __init__(
#             self, 
#             input_size, 
#             output_size, 
#             hidden_size, 
#             num_layers
#         ):
#         super(LSTM, self).__init__()
        
#         self.num_layers = num_layers
#         self.hidden_size = hidden_size
        
#         self.lstm = nn.LSTM(
#             input_size=input_size, 
#             hidden_size=hidden_size,
#             num_layers=num_layers, 
#             batch_first=True
#         )
        
#         self.fc = nn.Linear(hidden_size, output_size)

#     def forward(self, x):
#         h_0 = Variable(torch.zeros(self.num_layers, x.size(0), self.hidden_size))
        
#         c_0 = Variable(torch.zeros(self.num_layers, x.size(0), self.hidden_size))
        
#         # Propagate input through LSTM
#         ula, (h_out, _) = self.lstm(x, (h_0, c_0))
#         print("Shape of ula:", ula.shape)  # Debugging line to check shape
#         print("Shape of h_out:", h_out.shape)  # Debugging line to check shape

#         h_out = h_out.view(-1, self.hidden_size)
#         print("Shape of h_out after view:", h_out.shape)  # Debugging line to check shape

#         #out = self.fc(h_out) # previous version
        
#         # h_out has shape (num_layers, batch, hidden_size)
#         last_layer_h = h_out[-1]           # now shape is (batch, hidden_size) = (16, 64)
#         out = self.fc(last_layer_h)        # → (16, 24)

#         # return out
#         return out.unsqueeze(-1) 
    
    # def predict(self, src, trg_len=1, teacher_forcing_ratio=0.5):
    #     """
    #     src: [batch_size, src_len] (we'll reshape internally to [batch, seq, 1])
    #     trg_len: length of the target sequence to predict
    #     teacher_forcing_ratio: probability of using ground truth as next input
    #     """
    #     batch_size = src.size(0)
    #     src = src.unsqueeze(-1)
    #     src_len = src.size(1)
    #     outputs = torch.zeros(batch_size, trg_len, device=src.device)
    #     outputs[:, 0] = src[:, -1, 0]
    #     hidden = None
    #     for t in range(1, trg_len):
    #         # Prepare input for the decoder
    #         input_step = outputs[:, t - 1].unsqueeze(1).unsqueeze(-1)
    #         if hidden is None:
    #             hidden = (torch.zeros(self.num_layers, batch_size, self.hidden_size).to(src.device),
    #                       torch.zeros(self.num_layers, batch_size, self.hidden_size).to(src.device))
    #         # Run the decoder
    #         output_step, hidden = self.lstm(input_step, hidden)
    #         output_step = output_step.squeeze(1)
    #         output_step = self.fc(output_step)
    #         outputs[:, t] = output_step.squeeze(-1)
    #         # Apply teacher forcing
    #         if torch.rand(1).item() < teacher_forcing_ratio:
    #             outputs[:, t] = src[:, t, 0]
    #         else:
    #             outputs[:, t] = output_step.squeeze(-1)
    #     return outputs