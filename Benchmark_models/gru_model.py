import torch
import torch.nn as nn

class GRUModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_layers, output_dim, dropout_prob):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout_prob if num_layers > 1 else 0
        )
        self.fc = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        # x shape: (batch_size, sequence_length, input_dim)
        gru_out, _ = self.gru(x)
        # 我们只取序列中最后一个时间步的输出来进行预测
        # gru_out shape: (batch_size, sequence_length, hidden_dim)
        last_time_step_out = gru_out[:, -1, :]
        # last_time_step_out shape: (batch_size, hidden_dim)
        out = self.fc(last_time_step_out)
        # out shape: (batch_size, output_dim)
        return out