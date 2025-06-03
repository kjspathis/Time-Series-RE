import torch
import torch.nn as nn


class EncoderLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # batch_first=True means inputs are [batch, seq_len, feat_dim]
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)

    def forward(self, x):
        """
        x: [batch_size, seq_len, input_size]  (here input_size=1)
        returns:
           outputs:    [batch_size, seq_len, hidden_size]  (we won't use per‐step outputs in this example)
           (h_n, c_n): each is [num_layers, batch_size, hidden_size]
        """
        outputs, (h_n, c_n) = self.lstm(x)
        return h_n, c_n


class DecoderLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=1):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        # The decoder takes in (prev_output) one step at a time, so input_size=1
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        # Project from hidden_size -> 1 (scalar output per step)
        self.fc_out = nn.Linear(hidden_size, 1)

    def forward(self, x, hidden):
        """
        x:      [batch_size, 1, input_size]   (we feed one step at a time)
        hidden: tuple (h_n, c_n), each [num_layers, batch, hidden_size]
        returns:
          output_step: scalar predictions [batch_size, 1]
          hidden:      updated hidden state tuple
        """
        # LSTM step:
        out_seq, (h_n, c_n) = self.lstm(x, hidden)
        # out_seq: [batch_size, 1, hidden_size]
        # Project to a scalar value:
        output_step = self.fc_out(out_seq.squeeze(1))  # → [batch_size, 1]
        return output_step.unsqueeze(-1), (h_n, c_n)
        # We unsqueeze(-1) to keep shape [batch_size, 1, 1]


class Seq2Seq(nn.Module):
    def __init__(self, encoder: EncoderLSTM, decoder: DecoderLSTM, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device

    def forward(self, src, trg=None, teacher_forcing_ratio=0.5):
        """
        src: [batch_size, src_len]        (we'll reshape internally to [batch, seq, 1])
        trg: [batch_size, trg_len] or None (similarly reshape)
        teacher_forcing_ratio: float ∈ [0,1]
        
        Returns:
          outputs: [batch_size, trg_len]  (the predicted sequence)
        """
        batch_size, src_len = src.size()
        trg_len = src_len  # here, source length = 24, target length = 24
        # Prepare tensor to hold decoder outputs
        outputs = torch.zeros(batch_size, trg_len, device=self.device)

        # 1) Encode:
        # reshape src → [batch, src_len, 1]
        src = src.unsqueeze(-1)  # [batch, 24, 1]
        h_n, c_n = self.encoder(src)  # each: [num_layers, batch, hidden_size]

        # 2) Initialize first decoder input:
        # We can start decoding by feeding the last value of src, or a zero. 
        # Here we’ll feed the last input time‐step as the first “prev_output.”
        # That is: prev_y = src[:, -1, :] → [batch, 1]
        prev_y = src[:, -1, :]  # [batch, 1, 1]
        # Collapse to [batch, 1] then re‐unsqueeze to [batch,1,1]
        prev_y = prev_y.squeeze(-1).unsqueeze(1)  # still [batch, 1, 1]

        hidden = (h_n, c_n)
        # 3) Loop over trg_len steps:
        for t in range(trg_len):
            # prev_y: [batch, 1, 1]
            output_step, hidden = self.decoder(prev_y, hidden)
            # output_step: [batch, 1, 1]  → a scalar prediction for time t
            # Save the scalar (remove dims 1 & 2):
            outputs[:, t] = output_step.view(batch_size)  # now outputs[:,t] is a scalar

            # Determine next input to decoder:
            if trg is not None and torch.rand(1).item() < teacher_forcing_ratio:
                # use ground‐truth:
                # trg[:, t]: → shape [batch], so reshape to [batch,1,1]
                next_input = trg[:, t].unsqueeze(-1).unsqueeze(-1)
            else:
                # use model’s own prediction:
                next_input = output_step  # already [batch,1,1]
            prev_y = next_input

        return outputs

if __name__ == "__main__":
    # Example usage:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = EncoderLSTM(input_size=1, hidden_size=64, num_layers=2).to(device)
    decoder = DecoderLSTM(input_size=1, hidden_size=64, num_layers=2).to(device)
    model = Seq2Seq(encoder, decoder, device).to(device)

    # Dummy data
    src = torch.randn(32, 24).to(device)  # batch of 32 sequences of length 24
    trg = torch.randn(32, 24).to(device)  # target sequences (optional)

    outputs = model(src, trg)
    print(outputs.shape)  # Should be [32, 24]

