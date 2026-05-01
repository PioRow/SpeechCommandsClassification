import sys

import torch
import torch.optim as optim
import os
import torch.utils.tensorboard as tb
from torchvision.transforms import  v2
from  tqdm import tqdm
class Trainer(object):
    def __init__(self):
        self.model = None
        self.num_classes= 12
        self.train_loader = None
        self.val_loader = None
        self.epoch=0
        self.learning_rate = 1e-3
        self.dro = 0
        self.batch_size=0
        self.patience = 5
        self.min_delta = 0.001
        self.sampling="raw"

    def set_model(self, model):
        self.model = model
        return self
    def set_sampling(self, sampling):
        self.sampling = sampling
        return self
    def set_batch_size(self, batch_size):
        self.batch_size = batch_size
        return self
    def set_dropout(self, dro):
        self.dro = dro
        return self
    def set_train_loader(self, train_loader):
        self.train_loader = train_loader
        return self
    def set_val_loader(self, val_loader):
        self.val_loader = val_loader
        return self
    def set_epoch(self, epoch):
        self.epoch = epoch
        return self
    def set_learning_rate(self, learning_rate):
        self.learning_rate = learning_rate
        return self
    def set_num_classes(self, num_classes):
        self.num_classes = num_classes
        return self
    def set_patience(self, patience):
        self.patience = patience
        return self
    def build(self):
        return self
    def name(self):
        name= (f"{self.model.__class__.__name__}_classes-{self.num_classes}_bs-{self.batch_size}_lr-{self.learning_rate}"
               f"_dp-{self.dro}_sampling-{self.sampling}")
        return name
    def train(self,
              optimizer_class=torch.optim.Adam,
              criterion_class=torch.nn.CrossEntropyLoss,):

        cwd=os.getcwd()
        total_batches=len(self.train_loader)
        name=self.name()
        os.makedirs(os.path.join(cwd,'checkpoints',f'{name}'), exist_ok=True)
        cp_path=os.path.join(cwd,'checkpoints',f'{name}','model.pth')
        log_file=os.path.join(cwd,'runs', name)
        writer=tb.SummaryWriter(log_dir=log_file)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(device)
        optimizer=optimizer_class(self.model.parameters(), lr=self.learning_rate)
        criterion=criterion_class()
        best_val_loss = float('inf')
        early_stop_count = 0
        pbar_epoch = tqdm(range(self.epoch), desc="Training Progress")
        for epoch in pbar_epoch:
            train_loss, train_correct, train_total = 0.0, 0, 0
            self.model.train()
            pbar_batch = tqdm(enumerate(self.train_loader),
                              total=total_batches,
                              leave=False,
                              desc=f"Epoch {epoch + 1}")
            for batch_idx, (inputs, targets) in pbar_batch:
                inputs, targets = inputs.to(device), targets.to(device)
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()
            avg_train_loss = train_loss / len(self.train_loader)
            train_acc = train_correct / train_total


            self.model.eval()
            val_loss, val_correct, val_total = 0.0, 0, 0
            with torch.no_grad():
                for inputs, targets in self.val_loader:
                    inputs, targets = inputs.to(device), targets.to(device)
                    outputs = self.model(inputs)
                    val_loss += criterion(outputs, targets).item()
                    _, predicted = outputs.max(1)
                    val_total += targets.size(0)
                    val_correct += predicted.eq(targets).sum().item()
            avg_val_loss = val_loss / len(self.val_loader)
            val_acc = val_correct / val_total

            writer.add_scalars("loss",{
                "train":avg_train_loss,
                "val":avg_val_loss
            },epoch)
            writer.add_scalars("accuracy",{
                "train":train_acc,
                "val":val_acc
            },epoch)
            pbar_epoch.set_postfix(val_acc=f"{val_acc:.2f}",
                                   val_loss=f"{avg_val_loss:.4f}",
                                   train_loss=f"{avg_train_loss:.4f}"
                                   )
            if avg_val_loss < (best_val_loss-self.min_delta):
                best_val_loss = avg_val_loss
                torch.save(self.model.state_dict(), cp_path)
                early_stop_count=0
            else:
                early_stop_count+=1
                if early_stop_count >= self.patience:
                    print(f"Early stopping in epoch {epoch+1}")
                    break

        writer.close()