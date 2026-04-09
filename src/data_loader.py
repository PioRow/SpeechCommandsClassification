import os
import torch
import torchaudio
import torchaudio.transforms as T
from torch.utils.data import Dataset, DataLoader, random_split


class SpeechCommandsDataset(Dataset):
    pass