import torch.nn as nn
import torch
import torch.nn.functional as F

DROP_RATE = 0.25

class GRUModel_v1_1(nn.Module):
    def __init__(self, input_dim=513, hidden_size=512, num_sources=1):
        super(GRUModel_v1_1, self).__init__()

        self.freq_encoder = nn.Sequential(
            nn.Conv1d(input_dim, 256, 3, padding='same'),
            nn.BatchNorm1d(256),  # Добавляем BatchNorm
            nn.ReLU(),
            nn.Dropout(DROP_RATE),
        )

        self.gru = nn.GRU(
            input_size=256, 
            hidden_size=hidden_size, 
            bidirectional=True, 
            batch_first=True,
            dropout=DROP_RATE if hidden_size > 256 else 0  # Добавляем dropout в GRU если много слоев
        )
        
        self.fc = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),  # Добавляем промежуточный слой
                nn.ReLU(),
                nn.Dropout(DROP_RATE),
                nn.Linear(hidden_size, input_dim),
            ) for _ in range(num_sources)
        ])
        self.num_sources = num_sources
        
        # Инициализация весов для лучшей сходимости
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        # x shape: [batch, freq_bins, time_steps]
        x = self.freq_encoder(x)  # -> [batch, 256, time_steps]

        x = x.transpose(1, 2)  # -> [batch, time_steps, 256]
        out, _ = self.gru(x)  # -> [batch, time_steps, hidden_size*2]

        masks = []
        for i in range(self.num_sources):
            # Более стабильное создание маски
            mask = self.fc[i](out)
            mask = torch.tanh(mask)  # [-1, 1]
            mask = 1.0 + mask  # [0, 2]
            
            # Мягкое ограничение маски (не жесткое clipping)
            mask = torch.sigmoid(mask) * 2.0  # Альтернативный вариант
            
            masks.append(mask.transpose(1, 2))

        return masks