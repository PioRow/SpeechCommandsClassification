from experiments.experiments_utils import *
from src.nets import *
from src.data_loader import *
from src.trainer import *
from src.src_utils import *


def setup_raw_experiment():
    for lr in lrs:
        for bs in batch_sizes:
            for dp in dps:
                conduct_full_experiment(lr, bs, dp)


def setup_oversampling_experiment():
    for lr in lrs:
        for bs in batch_sizes:
            for dp in dps:
                conduct_full_experiment(lr, bs, dp,'oversampling')

def setup_undersampling_experiment():
    for lr in lrs:
        for bs in batch_sizes:
            for dp in dps:
                conduct_full_experiment(lr, bs, dp,'undersampling')




def conduct_full_experiment(lr, bs, dp,sampling='raw'):
    trans = KeywordTransformer(num_classes=12, dropout=dp)
    rnn = SpeechRNN(num_classes=12, dropout=dp)
    dsM = SpeechCommandsDatasetManager()
    (
        dsM.set_classes(all_classes)
        .set_batch_size(bs)
        .build()
    )
    t1 = Trainer()
    (
        t1.set_model(trans)
        .set_learning_rate(lr)
        .set_batch_size(bs)
        .set_dropout(dp)
        .set_train_loader(dsM.get_train(sampling))
        .set_val_loader(dsM.get_val())
        .set_num_classes(12)
        .set_sampling(sampling)
        .set_epoch(50)
        .build()
        .train()
    )
    t2 = Trainer()
    (
        t1.set_model(rnn)
        .set_learning_rate(lr)
        .set_batch_size(bs)
        .set_dropout(dp)
        .set_train_loader(dsM.get_train(sampling))
        .set_val_loader(dsM.get_val())
        .set_num_classes(12)
        .set_sampling(sampling)
        .set_epoch(50)
        .build()
        .train()
    )