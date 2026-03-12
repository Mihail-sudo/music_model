import torch.nn as nn
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch

DROP_RATE = 0.25
class GRUModel(nn.Module):
    def __init__(self, input_dim=513, hidden_size=512, num_sources=1):
        super(GRUModel, self).__init__()

        self.freq_encoder = nn.Sequential(
            nn.Conv1d(input_dim, 256, 3, padding='same'),
            nn.ReLU(),
            nn.Dropout(DROP_RATE),
        )

        self.gru = nn.GRU(input_size=256, hidden_size=hidden_size, bidirectional=True, batch_first=True)
        self.fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size * 2, input_dim),
            ) for _ in range(num_sources)
        ])
        self.num_sources = num_sources

    def forward(self, x):
        # x shape: [batch, freq_bins, time_steps]
        x = self.freq_encoder(x)  # -> [batch, 256, time_steps]

        x = x.transpose(1, 2)  # -> [batch, time_steps, 256]
        out, _ = self.gru(x)  # -> [batch, time_steps, hidden_size*2]

        masks = []
        for i in range(self.num_sources):
            mask = mask = 1.0 + torch.tanh(self.fc[i](out))
            # mask = mask.clamp(0, 2.0)
            # mask = torch.relu(self.fc[i](out))
            masks.append(mask.transpose(1, 2))

        return masks # list of 4 masks
