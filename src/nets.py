import torch
import torch.nn as nn
from src.src_utils import  SEQUENCE_LEN

class KeywordTransformer(nn.Module):
    def __init__(self, input_dim=40, num_heads=4, num_layers=6, num_classes=12, dim_feedforward=512,dropout=0.3):
        super(KeywordTransformer, self).__init__()
        self.embedding = nn.Linear(input_dim, 128)
        self.emb_dropout = nn.Dropout(dropout)
        self.pos_encoder = nn.Parameter(torch.randn(1, SEQUENCE_LEN, 128)*0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=num_heads,
            dim_feedforward=dim_feedforward,
            activation='gelu',
            dropout=dropout,
            batch_first=True,
            norm_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.layer_norm = nn.LayerNorm(128)
        self.classifier = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.embedding(x)
        x = self.emb_dropout(x)
        x=x+self.pos_encoder
        x = self.transformer_encoder(x)
        x = x.mean(dim=1)
        x=self.layer_norm(x)
        return self.classifier(x)


class SpeechRNN(nn.Module):
    def __init__(self, input_size=40, hidden_size=128, num_layers=6, num_classes=12,dropout=0.3):
        super(SpeechRNN, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, bidirectional=True, dropout=dropout)


        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]
        out = self.classifier(last_time_step)
        return out