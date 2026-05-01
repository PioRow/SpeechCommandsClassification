from experiments.experiments_utils import  *
from src.nets import *
from src.data_loader import *
from src.trainer import *
from src.src_utils import *
def setup_experiment():
    for lr in lrs:
        for bs in batch_sizes:
            for dp in dps:
                conduct_bin_experiment(lr,bs,dp)


def conduct_bin_experiment(lr,bs,dp):
    trans=KeywordTransformer(num_classes=3,dropout=dp)
    rnn=SpeechRNN(num_classes=3,dropout=dp)
    dsM=SpeechCommandsDatasetManager()
    (
        dsM.set_classes(warden_classes)
        .set_batch_size(bs)
        .build(is_filter=True)
    )
    t1=Trainer()
    (
        t1.set_model(trans)
        .set_learning_rate(lr)
        .set_batch_size(bs)
        .set_dropout(dp)
        .set_train_loader(dsM.get_train())
        .set_val_loader(dsM.get_val())
        .set_num_classes(3)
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
        .set_train_loader(dsM.get_train())
        .set_val_loader(dsM.get_val())
        .set_num_classes(3)
        .set_epoch(50)
        .build()
        .train()
    )
