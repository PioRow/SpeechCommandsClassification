import os
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torchvision import models
from tensorboard.backend.event_processing import event_accumulator
from src.nets import *
from torch.utils.tensorboard import SummaryWriter
def save_plots_for_models(log_dir,to_run):
    for model_name in os.listdir(log_dir):
        if model_name not in to_run:
            continue
        model_path = os.path.join(log_dir, model_name)


        plt.figure(figsize=(10, 6))

        run_path = model_path

        for loss,name in zip(["loss_train","loss_val"],["training","validation"]):
            loss_path = os.path.join(run_path, loss)

            ea=event_accumulator.EventAccumulator(loss_path)
            ea.Reload()
            tag="loss"
            data = ea.Scalars(tag)
            df = pd.DataFrame(data)

            label = f"{name} loss"
            plt.plot(df["step"], df["value"], label=label)


        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True, alpha=0.3)
        save_path = os.path.join("figs",f"{model_name}_loss.png")
        plt.savefig(save_path)

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        for acc, name in zip(["accuracy_train", "accuracy_val"], ["training", "validation"]):
            acc_path = os.path.join(run_path, acc)

            ea = event_accumulator.EventAccumulator(acc_path)
            ea.Reload()
            tag = "accuracy"

            data = ea.Scalars(tag)
            df = pd.DataFrame(data)

            label = f"{name} accuracy"
            plt.plot(df["step"], df["value"], label=label)

        plt.xlabel("Epochs")
        plt.ylabel("accuracy")
        plt.legend()
        plt.grid(True, alpha=0.3)
        save_path = os.path.join("figs", f"{model_name}_accuracy.png")
        plt.savefig(save_path)

        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    best_3_calsses = [
        'SpeechRNN_classes-3_bs-64_lr-0.001_dp-0.3_sampling-raw',
        'KeywordTransformer_classes-3_bs-128_lr-0.001_dp-0.3_sampling-raw'
    ]
    best_10_calsses = [
        'SpeechRNN_classes-10_bs-128_lr-0.001_dp-0.3_sampling-raw',
        'KeywordTransformer_classes-10_bs-64_lr-0.001_dp-0.3_sampling-raw'
    ]
    best_12_classes_raw = [
        'SpeechRNN_classes-12_bs-64_lr-0.001_dp-0.3_sampling-raw',
        'KeywordTransformer_classes-12_bs-64_lr-0.001_dp-0.3_sampling-raw'
    ]
    best_12_classes_undersampling = [
        'SpeechRNN_classes-12_bs-64_lr-0.001_dp-0.5_sampling-undersampling',
        'KeywordTransformer_classes-12_bs-128_lr-0.001_dp-0.3_sampling-undersampling'
    ]
    best_12_classes_oversampling = [
        'SpeechRNN_classes-12_bs-64_lr-0.0001_dp-0.3_sampling-oversampling',
        'KeywordTransformer_classes-12_bs-64_lr-0.001_dp-0.3_sampling-oversampling'
    ]
    to_run=best_3_calsses+best_10_calsses+best_12_classes_raw+best_12_classes_undersampling+best_12_classes_oversampling
    save_plots_for_models("runs",to_run)
