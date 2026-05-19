from odps_io import table_reader
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from torch.utils.data import Dataset, DataLoader
from torch.utils import data



def cos_simi(x, y):
    num = x.dot(y.T)
    denom = np.linalg.norm(x) * np.linalg.norm(y)
    sim = (num / denom) if denom != 0 else 0
    return sim if not np.isnan(sim) else 0



def ranked_list(dataset):
    rl = {}
    for qid in dataset:
        rl[qid] = list(dataset[qid].keys())
    return rl


def simi_docs(doc0, doc1, stats_feature_dict, var_feature_dict):
    stats_doc0, stats_doc1 = np.array(stats_feature_dict[doc0]), np.array(stats_feature_dict[doc1])
    var_doc0, var_doc1 = np.array(var_feature_dict[doc0]), np.array(var_feature_dict[doc1])
    simi_tfidf = cos_simi(stats_doc0, stats_doc1)
    simi_d2v = cos_simi(var_doc0, var_doc1)
    return [simi_tfidf, simi_d2v]


def simi_list(dataset, stats_feature_dict, var_feature_dict):
    rl = ranked_list(dataset)
    sl = {}
    for qid in rl:
        sl[qid] = [simi_docs(rl[qid][0], rl[qid][1],stats_feature_dict, var_feature_dict)]
        for i in range(1, 499):
            simi_0 = simi_docs(rl[qid][i-1], rl[qid][i], stats_feature_dict, var_feature_dict)
            simi_1 = simi_docs(rl[qid][i], rl[qid][i+1], stats_feature_dict, var_feature_dict)
            simi = [(simi_0[0] + simi_1[0]) / 2, (simi_0[1] + simi_1[1]) / 2]
            sl[qid].append(simi)
        sl[qid].append(simi_docs(rl[qid][498], rl[qid][499], stats_feature_dict, var_feature_dict))
    return sl






def data_preparation(df, method='train'):
    if method == 'pred':
        df['label'] = 0

    mm = MinMaxScaler()
    df['rs'] = mm.fit_transform(df[['rs']]).reshape(-1)

    group_df = df.groupby('query')
    train_dict = {}
    stats_feature_dict = {}
    var_feature_dict = {}
    label_dict = {}
    for qid in group_df.groups.keys():
        train_dict[str(qid)] = {}
        qid_df = group_df.get_group(qid)
        for idx, row in qid_df.iterrows():
            stats_feature_dict[str(int(row['shid']))] = [row['ipv_28d'], row['ipv_uv_28d'], row['book_ord_cnt_28d'],
                                                         row['book_jys_28d']]
            var_feature_dict[str(int(row['shid']))] = [row['check_label_30d_count'], row['check_label_30d_max'],
                                                       row['check_label_30d_avg'], row['check_label_30d_med']]
            train_dict[str(qid)][str(int(row['shid']))] = row['rs']
            if row['label'] == 1 and method == 'train':
                if str(qid) not in label_dict.keys():
                    label_dict[str(qid)] = [str(int(row['shid']))]
                else:
                    label_dict[str(qid)].extend([str(int(row['shid']))])
            elif method == 'pred':
                label_dict[str(qid)] = [0] * len(train_dict[str(qid)].keys())

    train_sl = simi_list(train_dict, stats_feature_dict, var_feature_dict)


    X_train, y_train = [], []
    for key in train_dict:
        scores = np.array(list(train_dict[key].values()))
        stats = np.array(train_sl[key])
        input_features = np.column_stack((scores, stats))
        if key in label_dict.keys() and method == 'train':
            is_rel = list(map(lambda x: 1 if x in label_dict[key] else 0, train_dict[key].keys()))
        else:
            is_rel = [0] * len(train_dict[key].keys())
        X_train.append(input_features.tolist())
        y_train.append(is_rel)



    tensor_dataset = data.TensorDataset(torch.Tensor(X_train), torch.Tensor(y_train))
    if method == 'train':
        data_loader = data.DataLoader(dataset=tensor_dataset, batch_size=15, shuffle=True, pin_memory=True)
    elif method == 'pred':
        data_loader = data.DataLoader(dataset=tensor_dataset, batch_size=15, shuffle=False, pin_memory=True)


    return data_loader



# class IterDataSet(Dataset):
#     def __init__(self, data):
#         self.feature = data[0]
#         self.label = data[1]
#
#
#     def __getitem__(self, index):
#         feature = self.feature[index]
#         label = self.label[index]
#
#         return feature, label
#
#     def __len__(self):
#         return len(self.feature)



class IterDataSet(Dataset):
    def __init__(self, data, competitive_pair_dict):
        self.feature = data[0]
        self.conv_feature = data[1]
        self.seq_feature = data[2]
        self.label = data[3]
        self.competitive_pair_dict = competitive_pair_dict


    def __getitem__(self, index):
        # target hotel feature
        feature = torch.from_numpy(self.feature[index])
        label = torch.tensor(self.label[index])
        conv_feature = torch.from_numpy(self.conv_feature[index])
        seq_feature = torch.from_numpy(self.seq_feature[index])

        # competitive hotel features
        retrive_index_list = self.competitive_pair_dict[index]
        feature_retrive = torch.from_numpy(self.feature[retrive_index_list])
        conv_retrive = torch.from_numpy(self.conv_feature[retrive_index_list])
        seq_retrive = torch.from_numpy(self.seq_feature[retrive_index_list])
        label_retrive = torch.from_numpy(self.label[retrive_index_list])
        # feature_retrive = np.take(self.feature, retrive_index_list, axis=0)
        # conv_retrive = np.take(self.conv_feature, retrive_index_list, axis=0)
        # seq_retrive = np.take(self.seq_feature, retrive_index_list, axis=0)
        # label_retrive = np.take(self.label, retrive_index_list, axis=0)

        return feature, label, conv_feature, seq_feature, feature_retrive, label_retrive, conv_retrive, seq_retrive

    def __len__(self):
        return len(self.feature)
