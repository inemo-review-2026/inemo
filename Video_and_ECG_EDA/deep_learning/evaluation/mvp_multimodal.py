import numpy as np
import scipy.io
import scipy.stats as stats
import matplotlib.pyplot as plt
import pandas as pd
import random
import time

import os
from pathlib import Path

from sklearn import preprocessing
from sklearn.utils import shuffle
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score
from sklearn.model_selection import GroupKFold

from torch.utils.data import Dataset, DataLoader
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as utils_data
from torch.autograd import Variable

from datasets import DFDataset
from net import Model_LAV

import pickle

def load_pickle(path):
    with open(path, 'rb') as file:
        return pickle.load(file)

def calc_f1_acc_preds_targets(dataloader, model):
    preds = []
    targets = []
    for x_video, x_bio, target in dataloader:
        x_video, x_bio, target = x_video.float().to(device), x_bio.float().to(device), target.float().to(device)
        preds.append(model(x_video, x_bio)[0].cpu().detach().numpy())
        targets.append(target[0].cpu().numpy())
    preds = np.array(preds)
    targets = np.array(targets)

    preds = (preds > 0).astype(int)
    targets = targets.astype(int)

    return (
        f1_score(targets[:, 0], preds[:, 0], average='weighted'),
        f1_score(targets[:, 1], preds[:, 1], average='weighted'),
        accuracy_score(targets[:, 0], preds[:, 0]),
        accuracy_score(targets[:, 1], preds[:, 1]),
        preds,
        targets
    )

labels_dict_infl = load_pickle('../INEMO/data_seq/Raw_ecg_eda_influencers/Labels_Dict.p')

names_infl = []
valences_infl = []
arousals_infl = []

for key, value in labels_dict_infl.items():
    names_infl.append(key)
    valences_infl.append(int(value[0] >= 7))
    arousals_infl.append(int(value[1] >= 7))

labels_infl = pd.DataFrame(
    {
        'index': names_infl,
        'a': arousals_infl,
        'v': valences_infl
    }
).set_index('index').dropna()

path_raw_bio_infl = "../INEMO/data_seq/Raw_ecg_eda_influencers/ecg_eda.p"
data_bio_infl = load_pickle(path_raw_bio_infl)
path_raw_aus_infl = "../INEMO/data_seq/Raw_ecg_eda_influencers/aus.p"
data_video_infl = load_pickle(path_raw_aus_infl)
labels_dict_cal = load_pickle('../INEMO/data_seq/labels/labels_dict.p')

names_cal = []
valences_cal = []
arousals_cal = []

for key, value in labels_dict_cal.items():
    names_cal.append(key)
    valences_cal.append(int(value[0] >= 7))
    arousals_cal.append(int(value[1] >= 7))

labels_cal = pd.DataFrame(
    {
        'index': names_cal,
        'a': arousals_cal,
        'v': valences_cal
    }
).set_index('index').dropna()

path_raw_bio_cal = "../INEMO/data_seq/Raw_ecg_eda_calibration/ecg_eda.p"
data_bio_cal = load_pickle(path_raw_bio_cal)

path_raw_aus_cal = "../INEMO/data_seq/Raw_ecg_eda_calibration/aus.p"
data_video_cal = load_pickle(path_raw_aus_cal)

scaler_bio_infl = preprocessing.StandardScaler().fit(np.vstack(list(data_bio_infl.values())))
scaler_video_infl = preprocessing.StandardScaler().fit(np.vstack(list(data_video_infl.values())))

scaler_bio_cal = preprocessing.StandardScaler().fit(np.vstack(list(data_bio_cal.values())))
scaler_video_cal = preprocessing.StandardScaler().fit(np.vstack(list(data_video_cal.values())))

data_bio2_infl = {}
for key, value in data_bio_infl.items():
    data_bio2_infl[key] = scaler_bio_infl.transform(value)

data_video2_infl = {}
for key, value in data_video_infl.items():
    data_video2_infl[key] = scaler_video_infl.transform(value)

data_bio2_cal = {}
for key, value in data_bio_cal.items():
    data_bio2_cal[key] = scaler_bio_cal.transform(value)

data_video2_cal = {}
for key, value in data_video_cal.items():
    data_video2_cal[key] = scaler_video_cal.transform(value)

keys_diff_infl = set(list(data_bio2_infl.keys())).difference(set(list(data_video2_infl.keys())))

for k in keys_diff_infl:
    data_bio2_infl.pop(k, None)

keys_diff_cal = set(list(data_bio2_cal.keys())).difference(set(list(data_video2_cal.keys())))

for k in keys_diff_cal:
    data_bio2_cal.pop(k, None)

shapes_bio_infl = []
for value in data_bio2_infl.values():
    shapes_bio_infl.append(value.shape[0])
shapes_bio_infl = np.array(shapes_bio_infl)
min_bio_s_infl = shapes_bio_infl.min()
max_bio_s_infl = shapes_bio_infl.max()

shapes_video_infl = []
for value in data_video_infl.values():
    shapes_video_infl.append(value.shape[0])
shapes_video_infl = np.array(shapes_video_infl)
min_video_s_infl = shapes_video_infl.min()
max_video_s_infl = shapes_video_infl.max()

shapes_bio_cal = []
for value in data_bio2_cal.values():
    shapes_bio_cal.append(value.shape[0])
shapes_bio_cal = np.array(shapes_bio_cal)
min_bio_s_cal = shapes_bio_cal.min()
max_bio_s_cal = shapes_bio_cal.max()

shapes_video_cal = []
for value in data_video_cal.values():
    shapes_video_cal.append(value.shape[0])
shapes_video_cal = np.array(shapes_video_cal)
min_video_s_cal = shapes_video_cal.min()
max_video_s_cal = shapes_video_cal.max()

max_bio_s = max(max_bio_s_infl, max_bio_s_cal)
max_video_s = max(max_video_s_infl, max_video_s_cal)

x_bio_seq_infl = {}
for key, value in data_bio2_infl.items():
    x_bio_seq_infl[key] = np.zeros((max_bio_s, 2))
    x_bio_seq_infl[key][:value.shape[0]] = value

x_video_seq_infl = {}
for key, value in data_video2_infl.items():
    x_video_seq_infl[key] = np.zeros((max_video_s, 34))
    x_video_seq_infl[key][:value.shape[0], :42] = value

x_bio_seq_cal = {}
for key, value in data_bio2_cal.items():
    x_bio_seq_cal[key] = np.zeros((max_bio_s, 2))
    x_bio_seq_cal[key][:value.shape[0]] = value

x_video_seq_cal = {}
for key, value in data_video2_cal.items():
    x_video_seq_cal[key] = np.zeros((max_video_s, 34))
    x_video_seq_cal[key][:value.shape[0], :42] = value

x_bio_seq_cal_and_infl = {}
for key, value in (dict(list(data_bio2_infl.items()) + list(data_bio2_cal.items()))).items():
    x_bio_seq_cal_and_infl[key] = np.zeros((max_bio_s, 2))
    x_bio_seq_cal_and_infl[key][:value.shape[0]] = value

x_video_seq_cal_and_infl = {}
for key, value in (dict(list(data_video2_cal.items()) + list(data_video2_infl.items()))).items():
    x_video_seq_cal_and_infl[key] = np.zeros((max_video_s, 34))
    x_video_seq_cal_and_infl[key][:value.shape[0], :42] = value

idx_infl = pd.Index(set(labels_infl.index.values).intersection(set(x_video_seq_infl.keys())))
y_infl = labels_infl.loc[idx_infl]
idx_cal = pd.Index(set(labels_cal.index.values).intersection(set(x_video_seq_cal.keys())))
y_cal = labels_cal.loc[idx_cal]
groups = [l.split('_')[0] for l in list(y_infl.index)]
y_infl_shuffled, groups_shuffled = shuffle(y_infl, groups)
n_splits = 5
group_kfold = GroupKFold(n_splits=n_splits)
group_kfold.get_n_splits(y_infl_shuffled, groups_shuffled)

def get_y_cal_part_by_y_infl_part(y_infl_part, y_cal):
    id_set = set([x.split('_')[0] for x in list(y_infl_part.index)])
    return y_cal[pd.Series({x: x.split('_')[0] in id_set for x in y_cal.index})]

def makedir(path):
    if not os.path.isdir(path):
        os.makedirs(path)

model = Model_LAV()
num_epoch = 30
learning_rate = 2e-4
device = 'cuda'
exp_name = 'exp_v1'
makedir(exp_name)

def calc_f1_acc_preds_targets_pid(dataloader, model):
    preds = []
    targets = []
    pids = []
    for x_video, x_bio, target, pid in dataloader:
        x_video, x_bio, target = x_video.float().to(device), x_bio.float().to(device), target.float().to(device)
        preds.append(model(x_video, x_bio)[0].cpu().detach().numpy())
        targets.append(target[0].cpu().numpy())
        pids.append(pid[0])
    preds = np.array(preds)
    targets = np.array(targets)
    pids = np.array(pids)

    preds = (preds > 0).astype(int)
    targets = targets.astype(int)

    return (
        f1_score(targets[:, 0], preds[:, 0], average='weighted'),
        f1_score(targets[:, 1], preds[:, 1], average='weighted'),
        accuracy_score(targets[:, 0], preds[:, 0]),
        accuracy_score(targets[:, 1], preds[:, 1]),
        preds,
        targets,
        pids
    )


f1_acc_test_allfolds_infl_and_cal = []
f1_acc_test_allfolds_cal = []
f1_acc_test_allfolds_infl = []
preds_test_allfolds_infl_and_cal = []
targets_test_allfolds_infl_and_cal = []
pids_test_allfolds_infl_and_cal = []
preds_test_allfolds_infl = []
targets_test_allfolds_infl = []
pids_test_allfolds_infl = []
preds_test_allfolds_cal = []
targets_test_allfolds_cal = []
pids_test_allfolds_cal = []

class DFDataset(Dataset):
    def __init__(self, y_df, is_infl_and_cal=False, is_infl=False):
        self.y_df = y_df
        self.is_infl = is_infl
        self.is_infl_and_cal = is_infl_and_cal

    def __getitem__(self, index):
        if self.is_infl_and_cal:
            x_video = x_video_seq_cal_and_infl[self.y_df.iloc[index].name]
            x_bio = x_bio_seq_cal_and_infl[self.y_df.iloc[index].name]
        elif self.is_infl:
            x_video = x_video_seq_infl[self.y_df.iloc[index].name]
            x_bio = x_bio_seq_infl[self.y_df.iloc[index].name]
        else:
            x_video = x_video_seq_cal[self.y_df.iloc[index].name]
            x_bio = x_bio_seq_cal[self.y_df.iloc[index].name]
        x_video = np.nan_to_num(x_video)
        x_bio = np.nan_to_num(x_bio)
        y = self.y_df.iloc[index].to_numpy()
        return x_video, x_bio, y, self.y_df.iloc[index].name

    def __len__(self):
        return len(self.y_df)

for s, (train_index, test_index) in enumerate(group_kfold.split(y_infl, y_infl, groups)):
    print(
                'Fold {}'.format(s)
    )
    y_infl_train = y_infl.iloc[train_index]
    y_infl_test = y_infl.iloc[test_index]
    y_cal_train = get_y_cal_part_by_y_infl_part(y_infl_train, y_cal)
    y_cal_test = get_y_cal_part_by_y_infl_part(y_infl_test, y_cal)

    dataset_train = DFDataset(pd.concat([y_infl_train, y_cal_train]), is_infl_and_cal=True, is_infl=False)
    dataset_train_infl = DFDataset(y_infl_train, is_infl_and_cal=False, is_infl=True)
    dataset_train_cal = DFDataset(y_cal_train, is_infl_and_cal=False, is_infl=False)

    dataset_test = DFDataset(pd.concat([y_infl_test, y_cal_test]), is_infl_and_cal=True, is_infl=False)
    dataset_test_infl = DFDataset(y_infl_test, is_infl_and_cal=False, is_infl=True)
    dataset_test_cal = DFDataset(y_cal_test, is_infl_and_cal=False, is_infl=False)

    dataloader_train = DataLoader(dataset_train, batch_size=64)
    dataloader_train_infl = DataLoader(dataset_train_infl, batch_size=64)
    dataloader_train_cal = DataLoader(dataset_train_cal, batch_size=64)

    dataloader_test = DataLoader(dataset_test)
    dataloader_test_infl = DataLoader(dataset_test_infl)
    dataloader_test_cal = DataLoader(dataset_test_cal)

    model = Model_LAV().to(device)
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    loss_fct = nn.BCEWithLogitsLoss()

    cum_loss = 0
    niters = 0
    f1_acc_test_fold_infl_and_cal = []
    f1_acc_test_fold_infl = []
    f1_acc_test_fold_cal = []
    f1_acc_train_prev_infl_and_cal = [0, 0, 0, 0]


    for epoch in range(num_epoch):
        for batch_idx, (x_video, x_bio, target, pid) in enumerate(dataloader_train):
            optimizer.zero_grad()

            x_video, x_bio, target = x_video.float().to(device), x_bio.float().to(device), target.float().to(device)
            pred = model(x_video, x_bio)
            loss = loss_fct(pred, target)

            loss.backward()
            optimizer.step()
            cum_loss += loss.item()
            niters += 1

        if (epoch + 1) % 1 == 0:

            f1_acc_test_allfolds_infl_and_cal

            print(
                'Epoch [{}/{}], Loss: {:.3f}'.format(
                    epoch+1, num_epoch, cum_loss / niters
                )
            )
            f1_acc_train_infl_and_cal_preds_targets = calc_f1_acc_preds_targets_pid(dataloader_train, model)
            f1_acc_train_infl_and_cal = f1_acc_train_infl_and_cal_preds_targets[:4]
            preds_targets_pids_train_infl_and_cal = f1_acc_train_infl_and_cal_preds_targets[4:]
            if (f1_acc_train_infl_and_cal == (1, 1, 1, 1)) & (f1_acc_train_prev_infl_and_cal == (1, 1, 1, 1)):
                break
            f1_acc_train_prev_infl_and_cal = f1_acc_train_infl_and_cal
            print(
                'Train a f1:{:.3f} acc:{:.3f}, train v f1:{:.3f} acc:{:.3f}'.format(
                    f1_acc_train_infl_and_cal[0], f1_acc_train_infl_and_cal[1], f1_acc_train_infl_and_cal[2], f1_acc_train_infl_and_cal[3]
                )
            )

            f1_acc_test_infl_and_cal_preds_targets = calc_f1_acc_preds_targets_pid(dataloader_test, model)
            f1_acc_test_infl_and_cal = f1_acc_test_infl_and_cal_preds_targets[:4]
            preds_targets_pids_test_infl_and_cal = f1_acc_test_infl_and_cal_preds_targets[4:]
            print(
                'Infl and cal test a f1:{:.3f} acc:{:.3f}, test v f1:{:.3f} acc:{:.3f}'.format(
                    f1_acc_test_infl_and_cal[0], f1_acc_test_infl_and_cal[1], f1_acc_test_infl_and_cal[2], f1_acc_test_infl_and_cal[3]
                )
            )
            f1_acc_test_infl_preds_targets = calc_f1_acc_preds_targets_pid(dataloader_test_infl, model)
            f1_acc_test_infl = f1_acc_test_infl_preds_targets[:4]
            preds_targets_pids_test_infl = f1_acc_test_infl_preds_targets[4:]
            print(
                'Infl test a f1:{:.3f} acc:{:.3f}, test v f1:{:.3f} acc:{:.3f}'.format(
                    f1_acc_test_infl[0], f1_acc_test_infl[1], f1_acc_test_infl[2], f1_acc_test_infl[3]
                )
            )

            f1_acc_test_cal_preds_targets = calc_f1_acc_preds_targets_pid(dataloader_test_cal, model)
            f1_acc_test_cal = f1_acc_test_cal_preds_targets[:4]
            preds_targets_pids_test_cal = f1_acc_test_cal_preds_targets[4:]
            print(
                'Cal test a f1:{:.3f} acc:{:.3f}, test v f1:{:.3f} acc:{:.3f}'.format(
                    f1_acc_test_cal[0], f1_acc_test_cal[1], f1_acc_test_cal[2], f1_acc_test_cal[3]
                )
            )

            f1_acc_test_fold_infl_and_cal.append(f1_acc_test_infl_and_cal)
            f1_acc_test_fold_infl.append(f1_acc_test_infl)
            f1_acc_test_fold_cal.append(f1_acc_test_cal)

            cum_loss = 0
            niters = 0


    f1_acc_test_fold_infl_and_cal = np.array(f1_acc_test_fold_infl_and_cal)
    f1_acc_test_fold_infl = np.array(f1_acc_test_fold_infl)
    f1_acc_test_fold_cal = np.array(f1_acc_test_fold_cal)

    f1_acc_test_allfolds_infl_and_cal.append(f1_acc_test_fold_infl_and_cal.max(0))
    f1_acc_test_allfolds_infl.append(f1_acc_test_fold_infl.max(0))
    f1_acc_test_allfolds_cal.append(f1_acc_test_fold_cal.max(0))


    print('Saving model weights, predictions and gts for fold {!s}'.format(s))
    makedir('{!s}/fold_{!s}'.format(exp_name, s))
    torch.save(model.state_dict(), '{!s}/fold_{!s}/mvp_weights.pth'.format(exp_name, s))

    preds_test_allfolds_infl_and_cal.append(preds_targets_pids_test_infl_and_cal[0])
    targets_test_allfolds_infl_and_cal.append(preds_targets_pids_test_infl_and_cal[1])
    pids_test_allfolds_infl_and_cal.append(preds_targets_pids_test_infl_and_cal[2])

    preds_test_allfolds_infl.append(preds_targets_pids_test_infl[0])
    targets_test_allfolds_infl.append(preds_targets_pids_test_infl[1])
    pids_test_allfolds_infl.append(preds_targets_pids_test_infl[2])

    preds_test_allfolds_cal.append(preds_targets_pids_test_cal[0])
    targets_test_allfolds_cal.append(preds_targets_pids_test_cal[1])
    pids_test_allfolds_cal.append(preds_targets_pids_test_cal[2])

f1_acc_test_allfolds_infl_and_cal = np.array(f1_acc_test_allfolds_infl_and_cal)
f1_acc_test_allfolds_infl = np.array(f1_acc_test_allfolds_infl)
f1_acc_test_allfolds_cal = np.array(f1_acc_test_allfolds_cal)
preds_test_allfolds_infl_and_cal = np.concatenate(preds_test_allfolds_infl_and_cal)
targets_test_allfolds_infl_and_cal = np.concatenate(targets_test_allfolds_infl_and_cal)
pids_test_allfolds_infl_and_cal = np.concatenate(pids_test_allfolds_infl_and_cal)
preds_test_allfolds_infl = np.concatenate(preds_test_allfolds_infl)
targets_test_allfolds_infl = np.concatenate(targets_test_allfolds_infl)
pids_test_allfolds_infl = np.concatenate(pids_test_allfolds_infl)
preds_test_allfolds_cal = np.concatenate(preds_test_allfolds_cal)
targets_test_allfolds_cal = np.concatenate(targets_test_allfolds_cal)
pids_test_allfolds_cal = np.concatenate(pids_test_allfolds_cal)

# infl_and_cal_valence
cm_infl_and_cal_valence = confusion_matrix(targets_test_allfolds_infl_and_cal[:, 0], preds_test_allfolds_infl_and_cal[:, 0])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_infl_and_cal_valence)
disp.plot()
plt.savefig('{!s}/cm_infl_and_cal_valence.png'.format(exp_name))

# infl_and_cal_arousal
cm_infl_and_cal_arousal = confusion_matrix(targets_test_allfolds_infl_and_cal[:, 1], preds_test_allfolds_infl_and_cal[:, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_infl_and_cal_arousal)
disp.plot()
plt.savefig('{!s}/cm_infl_and_cal_arousal.png'.format(exp_name))

# infl_valence
cm_infl_valence = confusion_matrix(targets_test_allfolds_infl[:, 0], preds_test_allfolds_infl[:, 0])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_infl_valence)
disp.plot()
plt.savefig('{!s}/cm_infl_valence.png'.format(exp_name))

# infl_arousal
cm_infl_arousal = confusion_matrix(targets_test_allfolds_infl[:, 1], preds_test_allfolds_infl[:, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_infl_arousal)
disp.plot()
plt.savefig('{!s}/cm_infl_arousal.png'.format(exp_name))

# cal_valence
cm_cal_valence = confusion_matrix(targets_test_allfolds_cal[:, 0], preds_test_allfolds_cal[:, 0])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_cal_valence)
disp.plot()
plt.savefig('{!s}/cm_cal_valence.png'.format(exp_name))

# cal_arousal
cm_cal_arousal = confusion_matrix(targets_test_allfolds_cal[:, 1], preds_test_allfolds_cal[:, 1])
disp = ConfusionMatrixDisplay(confusion_matrix=cm_cal_arousal)
disp.plot()
plt.savefig('{!s}/cm_al_arousal.png'.format(exp_name))

f1_acc_test_allfolds_infl_and_cal, f1_acc_test_allfolds_infl, f1_acc_test_allfolds_cal
f1_acc_test_allfolds_cal.mean(0), f1_acc_test_allfolds_cal.std(0)
f1_acc_test_allfolds_infl.mean(0), f1_acc_test_allfolds_infl.std(0)
f1_acc_test_allfolds_infl_and_cal.mean(0), f1_acc_test_allfolds_infl_and_cal.std(0)
