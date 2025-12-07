import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class NextTokenGenerationModel(nn.Module):
    def __init__(self, vocab_size, hidden_dim=128, combine="concat"):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.combine = combine

        self.rnn = nn.LSTM(hidden_dim, hidden_dim, batch_first=True, bidirectional=True)

        out_dim = hidden_dim * 2 if combine == "concat" else hidden_dim
        self.fc = nn.Linear(hidden_dim, vocab_size)


    def forward(self, x, lengths):
 
        emb = self.embedding(x) 
        pack = pack_padded_sequence(emb, lengths.cpu(), batch_first=True, enforce_sorted=False)

        
        out, _ = self.rnn(pack) 
        out, _ = pad_packed_sequence(out, batch_first=True)

        hidden_forward = out[:, :, :out.size(2)//2]
        hidden_backward = out[:, :, out.size(2)//2:]

        # агрегация скрытых состояний в зависимости от self.combine
        # hidden_agg = hidden_forward + hidden_backward if self.combine == "sum" else torch.cat([hidden_forward, hidden_backward], dim=1)

        hidden_agg = hidden_forward + hidden_backward
        linear_out = self.fc(hidden_agg)

        return linear_out
