import os
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.data_loader import  SpeechCommandsDatasetManager
from src.src_utils import warden_classes,commands_classes,all_classes
from src.nets import *
def parse_model(name):
    parts = name.split('_')
    row = {
        "model": parts[0],
        "classes": int(parts[1].split('-')[1]),
        "bs": int(parts[2].split('-')[1]),
        "lr": float(parts[3].split('-')[1]),
        "dp": float(parts[4].split('-')[1]),
        "sampling": parts[5].split('-')[1]
    }
    return row

def evaluate_model(path,config,classes,is_filter=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dp=config['dp']
    bs=config['bs']

    if config['model']=='KeywordTransformer':
        model=KeywordTransformer(num_classes=config['classes'],dropout=dp)
    else:
        model= SpeechRNN(num_classes=config['classes'], dropout=dp)
    state_dict = torch.load(path, map_location=device)

    dsM = SpeechCommandsDatasetManager()
    (
        dsM.set_classes(classes)
        .set_batch_size(bs)
        .build(is_filter=is_filter)
    )
    test_loader=dsM.get_test()
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    tes_tq = tqdm(test_loader,
                  total=len(test_loader),
                  leave=False)
    with torch.no_grad():
        total=0
        correct=0
        for inputs, labels in tes_tq:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    config['accuracy']=correct/total
    return config
def compose_conf_matrix(model_path,config,classes,is_filter=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dp = config['dp']
    bs = config['bs']
    dsM = SpeechCommandsDatasetManager()
    (
        dsM.set_classes(classes)
        .set_batch_size(bs)
        .build(is_filter)
    )

    if config['model'] == 'KeywordTransformer':
        model = KeywordTransformer(num_classes=config['classes'], dropout=dp)
    else:
        model = SpeechRNN(num_classes=config['classes'], dropout=dp)
    path=os.path.join('checkpoints',model_path,'model.pth')
    state_dict = torch.load(path, map_location=device)
    test_loader = dsM.get_test()
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    tes_tq = tqdm(test_loader,
                  total=len(test_loader),
                  leave=False)
    all_preds = []
    all_targets = []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)

            _, preds = torch.max(outputs, 1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

        # Calculate the matrix
    cm = confusion_matrix(all_targets, all_preds)
    cm_perc=cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis]+1e-9)
    # Plotting
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_perc, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f'Confusion Matrix: {config["model"]}')
    plt.savefig(os.path.join('evaluation_results',f'classes_num_{config['classes']}',f'{config['sampling']}',f'confusion_matrix_{model_path}.png'))
def evaluate_3_classes(cp_dir='checkpoints'):
    data_rows=[]
    res_path=os.path.join('evaluation_results','classes_num_3')
    os.makedirs(res_path, exist_ok=True)
    for dir_name in os.listdir(cp_dir):
        config=parse_model(dir_name)
        if config['classes']==3:
           config=evaluate_model(os.path.join(cp_dir,dir_name,'model.pth'),config,warden_classes,is_filter=True)
           data_rows.append(config)
    df=pd.DataFrame(data_rows)
    df.to_csv(os.path.join(res_path, 'results.csv'),mode='a', index=True)
def evaluate_10_classes(cp_dir='checkpoints'):
    data_rows=[]
    res_path=os.path.join('evaluation_results','classes_num_10')
    os.makedirs(res_path, exist_ok=True)
    for dir_name in os.listdir(cp_dir):
        config=parse_model(dir_name)
        if config['classes']==10:
           config=evaluate_model(os.path.join(cp_dir,dir_name,'model.pth'),config,commands_classes)
           data_rows.append(config)
    df=pd.DataFrame(data_rows)
    df.to_csv(os.path.join(res_path, 'results.csv'),mode='a', index=True)

def evaluate_12_classes(cp_dir='checkpoints',sampling='raw'):
    data_rows = []
    res_path = os.path.join('evaluation_results', 'classes_num_12',sampling)
    os.makedirs(res_path, exist_ok=True)
    for dir_name in os.listdir(cp_dir):
        config = parse_model(dir_name)
        if config['classes'] == 12 and config['sampling']==sampling:

            config = evaluate_model(os.path.join(cp_dir, dir_name, 'model.pth'), config, all_classes)
            data_rows.append(config)
    df = pd.DataFrame(data_rows)
    df.to_csv(os.path.join(res_path, 'results.csv'), mode='a', index=True)
def ensamble_conf_matrix(model_pair,cp_dir='checkpoints'):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    configs=[]
    models=[]
    for m in model_pair:
        path= os.path.join(cp_dir,m,'model.pth')

        config= parse_model(m)
        configs.append(config)
        if config['model'] == 'KeywordTransformer':
            model = KeywordTransformer(num_classes=config['classes'], dropout=config['dp'])
        else:
            model = SpeechRNN(num_classes=config['classes'], dropout=config['dp'])
        state_dict = torch.load(path, map_location=device)

        model.load_state_dict(state_dict)
        model.to(device)
        model.eval()
        models.append(model)


    bs=configs[0]['bs']
    dsM = SpeechCommandsDatasetManager()
    (
        dsM.set_classes(all_classes)
        .set_batch_size(bs)
        .build()
    )
    test_loader = dsM.get_test()
    tes_tq = tqdm(test_loader,
                  total=len(test_loader),
                  leave=False)
    all_preds = []
    all_targets = []
    with (torch.no_grad()):
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            init_outputs = models[0](inputs)
            snd_outputs = models[1](inputs)
            _, init_preds = torch.max(init_outputs, 1)
            _,snd_preds = torch.max(snd_outputs, 1)
            preds=(snd_preds*(init_preds==0)+init_preds+(init_preds!=0)*9)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())



    cm = confusion_matrix(all_targets, all_preds)
    cm_perc = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_perc, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=all_classes, yticklabels=all_classes)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.title(f'Confusion Matrix: {config["model"]} ensamble')
    plt.savefig(
        os.path.join('evaluation_results', f'classes_num_12','ensamble', f'confusion_matrix_{config['model']}_ensamble.png'))


if __name__=="__main__":
    #evaluate_3_classes()

    best_3_calsses=[
        'SpeechRNN_classes-3_bs-64_lr-0.001_dp-0.3_sampling-raw','KeywordTransformer_classes-3_bs-128_lr-0.001_dp-0.3_sampling-raw'
    ]
    for m in best_3_calsses:
        config=parse_model(m)
        #compose_conf_matrix(m,config,warden_classes,True)
    #evaluate_10_classes()
    best_10_calsses = [
         'SpeechRNN_classes-10_bs-128_lr-0.001_dp-0.3_sampling-raw',
        'KeywordTransformer_classes-10_bs-64_lr-0.001_dp-0.3_sampling-raw'
    ]
    for m in best_10_calsses:
        config = parse_model(m)
        #compose_conf_matrix(m, config,commands_classes)
    for model_pair in zip(best_3_calsses,best_10_calsses):
        1+1
        #ensamble_conf_matrix(model_pair)
    #evaluate_12_classes()
    best_12_classes_raw = [
        'SpeechRNN_classes-12_bs-64_lr-0.001_dp-0.3_sampling-raw',
        'KeywordTransformer_classes-12_bs-64_lr-0.001_dp-0.3_sampling-raw'
    ]
    for m in best_12_classes_raw:
        config = parse_model(m)
        #compose_conf_matrix(m, config,all_classes)
    #evaluate_12_classes(sampling='oversampling')
    #evaluate_12_classes(sampling='undersampling')
    best_12_classes_undersampling = [
        'SpeechRNN_classes-12_bs-64_lr-0.001_dp-0.5_sampling-undersampling',
        'KeywordTransformer_classes-12_bs-128_lr-0.001_dp-0.3_sampling-undersampling'
    ]
    best_12_classes_oversampling = [
        'SpeechRNN_classes-12_bs-64_lr-0.0001_dp-0.3_sampling-oversampling',
        'KeywordTransformer_classes-12_bs-64_lr-0.001_dp-0.3_sampling-oversampling'
    ]
    for m in best_12_classes_undersampling:
        config = parse_model(m)
        compose_conf_matrix(m, config,all_classes)
    for m in best_12_classes_oversampling:
        config = parse_model(m)
       # compose_conf_matrix(m, config,all_classes)