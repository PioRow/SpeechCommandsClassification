
from torch.utils.data import WeightedRandomSampler
import torch
import torchaudio
import torchaudio.transforms as T
from torchvision.datasets import DatasetFolder
from torch.utils.data import  DataLoader
from src.src_utils import all_classes
import  os

class MFCCTransform:
    def __init__(self, sr=16000, n_mfcc=40, melkwargs=None):
        if melkwargs is None:
            melkwargs = {
                'n_mels': 64,
                'n_fft': 400,
                'hop_length': 160
            }
        self.sr = sr
        self.n_mfcc = n_mfcc
        self.mfcc_transform = T.MFCC(sample_rate=sr, n_mfcc=n_mfcc,
                            melkwargs=melkwargs)

    def __call__(self,data):
        waveform, sr=data
        if sr != self.sr:
            waveform=T.Resample(sr,self.sr)(waveform)
        if waveform.shape[1]<self.sr:
            waveform=torch.nn.functional.pad(waveform,(0,self.sr-waveform.shape[1]))
        elif waveform.shape[1]>self.sr:
            waveform=waveform[:,:self.sr]
        return self.mfcc_transform(waveform).squeeze(0).transpose(0, 1)


class SelectiveDataset(DatasetFolder):
    def __init__(self,root, selected_classes, sample_rate=16000, n_mfcc=40,
                transform=MFCCTransform,is_filter=False):
        self.root = root
        self.transform = transform(sr=sample_rate, n_mfcc=n_mfcc)
        self.selected_classes = selected_classes
        self.is_filter=is_filter
        super().__init__(
            root=root,
            loader=self.__loader__,
            extensions=('.wav',),
            transform=self.transform
        )
    @staticmethod
    def __loader__(path):
        return torchaudio.load(path)
    def find_classes(self, directory):
        if self.is_filter:
            class_to_idx={}
            all_folders = [d.name for d in os.scandir(directory) if d.is_dir()]

            for folder in all_folders:
                if folder=='silence':
                    class_to_idx[folder] = 1
                elif  folder=='unknown':
                    class_to_idx[folder] = 2
                else:
                    class_to_idx[folder] = 0
            return self.selected_classes, class_to_idx
        else:

            class_to_idx = {name: i for i, name in enumerate(self.selected_classes)}
            return self.selected_classes, class_to_idx

class SpeechCommandsDatasetManager:
    def __init__(self):
        self.root= os.path.join(os.getcwd(), "data",'processed')
        self.batch_size=32
        self.num_workers=2
        self.classes=all_classes
        self.transform=MFCCTransform

        self.train_ds=None
        self.val_ds=None
        self.test_ds=None
    def set_root(self,root):
        self.root = root
        return self
    def set_batch_size(self,batch_size):
        self.batch_size = batch_size
        return self
    def set_num_workers(self,num_workers):
        self.num_workers = num_workers
        return self
    def set_classes(self,classes):
        self.classes = classes
        return self
    def set_transform(self,transform):
        self.transform = transform
        return self

    def build(self,is_filter=False):
        self.train_ds=SelectiveDataset(os.path.join(self.root,'train'),self.classes,
                                           transform=self.transform,is_filter=is_filter)
        self.val_ds=SelectiveDataset(os.path.join(self.root,'val'),self.classes,transform=self.transform,is_filter=is_filter)
        self.test_ds=SelectiveDataset(os.path.join(self.root,'test'),self.classes,transform=self.transform,is_filter=is_filter)
        return self
    def get_train(self,mode="Raw"):
        if mode=="Raw":
            return DataLoader(
                dataset=self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        targets = torch.tensor([sample[1] for sample in self.train_ds.samples])
        class_counts = torch.bincount(targets)

        weights = 1. / class_counts.float()
        sample_weights = weights[targets]
        if mode == "oversampling":
            num_samples = class_counts.max().item() * len(class_counts)
        elif mode == "undersampling":
            num_samples = class_counts.min().item() * len(class_counts)
        else:
            return DataLoader(
                dataset=self.train_ds, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=int(num_samples),
            replacement=True
        )
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            sampler=sampler,
            num_workers=self.num_workers
        )
    def get_val(self):
        return DataLoader(
            dataset=self.val_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
    def get_test(self):
        return DataLoader(
            dataset=self.test_ds, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)