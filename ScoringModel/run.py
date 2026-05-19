import torch
import argparse
from data_processing import IterDataSet, data_preparation
from torch.utils.data import DataLoader
from scoring_model import ScoringModel
from training import train_model
from predicting import pred_write_odps
from utils import competitive_shid2idx
import numpy as np
import json



parser = argparse.ArgumentParser(description='manual to this script')
parser.add_argument("--tables", type=str, default="", help="")
parser.add_argument("--outputs", type=str, default="", help="")
args = parser.parse_args()

print('the args: ', args)


static_feature_dict = {}


if __name__ == '__main__':

    learn_rate = 0.001
    epoch = 6

    # process data and creat dataloader
    train_data, pred_data, static_feature_dict, dense_feature_dict, event_name_list, pred_shid_list = data_preparation(args.tables)
    # 调用这个函数会原地更改train和pred数据结构，最终想要的训练和预测数据需要drop掉shid,competitive_hotel列
    competitive_pair_dict_train = competitive_shid2idx(train_data)
    train_data.drop(['shid', 'competitive_hotel_list'], axis=1, inplace=True)

    conv_fea_result, seq_fea_result = [], []
    for idx, row in train_data.iloc[:, -7:-1].iterrows():
        temp_feature_conv = np.stack(
            (np.array(row['conv_mat_1y']), np.array(row['conv_mat_2y']), np.array(row['conv_mat_3y'])))
        temp_feature_seq = np.stack(
            (np.array(row['jy_seq']), np.array(row['ipv_seq']), np.array(row['demand_seq'])))
        conv_fea_result.append(temp_feature_conv)
        seq_fea_result.append(temp_feature_seq)


    train_dataset = (train_data.iloc[:, :-7].values, np.array(conv_fea_result), np.array(seq_fea_result), train_data.iloc[:, -1].values)
    train_dataset = IterDataSet(train_dataset, competitive_pair_dict_train)
    train_dataloader = DataLoader(train_dataset, batch_size=1024, shuffle=True)






    # train model
    model = ScoringModel(static_feature_dict, dense_feature_dict, emb_dim=128)
    print("Successfully initialize model. ")
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
    train_model(model, train_dataloader, epoch, optimizer)





    # predicting and writing result table
    competitive_pair_dict_pred = competitive_shid2idx(pred_data)
    pred_data.drop(['shid', 'competitive_hotel_list'], axis=1, inplace=True)
    print("Start processing pred data...")
    conv_fea_result, seq_fea_result = [], []
    for idx, row in pred_data.iloc[:, -7:-1].iterrows():
        temp_feature_conv = np.stack(
            (np.array(row['conv_mat_1y']), np.array(row['conv_mat_2y']), np.array(row['conv_mat_3y'])))
        # temp_feature = np.stack([(np.array(row['conv_mat_1y']))])
        # temp_feature = np.array(row['conv_mat_1y'])
        temp_feature_seq = np.stack(
            (np.array(row['jy_seq']), np.array(row['ipv_seq']), np.array(row['demand_seq'])))
        conv_fea_result.append(temp_feature_conv)
        seq_fea_result.append(temp_feature_seq)


    pred_dataset = (pred_data.iloc[:, :-7].values, np.array(conv_fea_result), np.array(seq_fea_result), pred_data.iloc[:, -1].values)
    pred_dataset = IterDataSet(pred_dataset, competitive_pair_dict_pred)
    pred_dataloader = DataLoader(pred_dataset, batch_size=1024, shuffle=False)


    print("Start inference process...")
    pred_write_odps(model, pred_dataloader, args.outputs, event_name_list, pred_shid_list)

    print('End.')

    torch.cuda.empty_cache()
