from odps_io import table_reader
import pandas as pd
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from utils import LogScaler, odps_table_reader
from torch.utils.data import Dataset, DataLoader



dense_columns = [
                 'ipv_1d', 'ipv_3d', 'ipv_7d', 'ipv_14d', 'ipv_28d', 'ipv_uv_1d', 'ipv_uv_3d',
                 'ipv_uv_7d', 'ipv_uv_14d', 'ipv_uv_28d', 'book_ord_cnt_1d', 'book_ord_cnt_3d', 'book_ord_cnt_7d',
                 'book_ord_cnt_14d', 'book_ord_cnt_28d', 'book_uv_1d', 'book_uv_3d', 'book_uv_7d', 'book_uv_14d',
                 'book_uv_28d', 'book_jys_1d', 'book_jys_3d', 'book_jys_7d', 'book_jys_14d', 'book_jys_28d',
                 'book_amt_1d', 'book_amt_3d', 'book_amt_7d', 'book_amt_14d', 'book_amt_28d', 'check_label_7d_max',
                 'check_label_7d_avg', 'check_label_7d_med', 'check_label_7d_min', 'check_label_7d_count',
                 'check_label_14d_max', 'check_label_14d_avg', 'check_label_14d_med', 'check_label_14d_min',
                 'check_label_14d_count', 'check_label_30d_max', 'check_label_30d_avg', 'check_label_30d_med',
                 'check_label_30d_min', 'check_label_30d_count', 'book_label_7d_max', 'book_label_7d_avg',
                 'book_label_7d_med', 'book_label_7d_min', 'book_label_7d_count', 'book_label_14d_max',
                 'book_label_14d_avg', 'book_label_14d_med', 'book_label_14d_min', 'book_label_14d_count',
                 'book_label_30d_max', 'book_label_30d_avg', 'book_label_30d_med', 'book_label_30d_min',
                 'book_label_30d_count', 'acc_label_7d', 'acc_label_15d', 'acc_label_30d', 'acc_label_45d',
                 'acc_label_60d', 'acc_demand_7d', 'acc_demand_15d', 'acc_demand_30d', 'acc_demand_45d', 'acc_demand_60d'
                 ]

categorical_columns = ['city_id', 'province_id', 'business_id', 'geohash5', 'geohash4', 'geohash3', 'star',
                       'brand_type', 'hotel_qua_type', 'hotel_pop_type']





def data_preparation(table_name):
    train_df, pred_df = odps_table_reader(table_name)

    train_df['tag'] = 'train'
    train_df['event_name'] = 'train_event'
    pred_df['tag'] = 'pred'
    pred_df['label'] = 0
    pred_df['label_jy'] = 0
    data = pd.concat([train_df, pred_df])



    # 标准化数值类型特征
    log_scaler = LogScaler()
    for col in dense_columns:
        # mm = MinMaxScaler()
        # feature_df[col] = mm.fit_transform(feature_df[[col]]).reshape(-1)
        data[col] = log_scaler.fit_transform(data[[col]])

    # 对于静态要做embedding的特征，训练集测试集应该综合起来，才能决定embedding的维度
    for col in categorical_columns:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])





    # 整理最终数据
    data = data[
        [
        #'city_id', 'province_id', 'business_id', 'geohash5', 'geohash4', 'geohash3', 'star', 'brand_type', 'hotel_qua_type', 'hotel_pop_type',
         'ipv_1d', 'ipv_3d', 'ipv_7d', 'ipv_14d', 'ipv_28d', 'ipv_uv_1d', 'ipv_uv_3d', 'ipv_uv_7d', 'ipv_uv_14d', 'ipv_uv_28d',
         'book_ord_cnt_1d', 'book_ord_cnt_3d', 'book_ord_cnt_7d', 'book_ord_cnt_14d', 'book_ord_cnt_28d', 'book_uv_1d',
         'book_uv_3d', 'book_uv_7d', 'book_uv_14d', 'book_uv_28d', 'book_jys_1d', 'book_jys_3d', 'book_jys_7d',
         'book_jys_14d', 'book_jys_28d', 'book_amt_1d', 'book_amt_3d', 'book_amt_7d', 'book_amt_14d', 'book_amt_28d',
         'check_label_7d_max', 'check_label_7d_avg', 'check_label_7d_med', 'check_label_7d_min', 'check_label_7d_count',
         'check_label_14d_max', 'check_label_14d_avg', 'check_label_14d_med', 'check_label_14d_min',
         'check_label_14d_count', 'check_label_30d_max', 'check_label_30d_avg', 'check_label_30d_med',
         'check_label_30d_min', 'check_label_30d_count', 'book_label_7d_max', 'book_label_7d_avg', 'book_label_7d_med',
         'book_label_7d_min', 'book_label_7d_count', 'book_label_14d_max', 'book_label_14d_avg', 'book_label_14d_med',
         'book_label_14d_min', 'book_label_14d_count', 'book_label_30d_max', 'book_label_30d_avg', 'book_label_30d_med',
         'book_label_30d_min', 'book_label_30d_count', 'acc_label_7d', 'acc_label_15d', 'acc_label_30d',
         'acc_label_45d', 'acc_label_60d', 'acc_demand_7d', 'acc_demand_15d', 'acc_demand_30d', 'acc_demand_45d', 'acc_demand_60d',
         'conv_mat_1y', 'conv_mat_2y', 'conv_mat_3y',
         'jy_seq', 'ipv_seq', 'demand_seq',
         'event_name', 'shid', 'tag', 'competitive_hotel_list',
         'label',
         ]]

    # 生成embedding confg
    static_feature_dict, dense_feature_dict = dict(), dict()
    for idx, col in enumerate(data.columns):
        if col in categorical_columns:
            static_feature_dict[col] = (len(data[col].unique()) + 1, idx)
        elif col in dense_columns:
            dense_feature_dict[col] = (1, idx)


    # 将dataframe里的conv 特征，解析成numpy array
    data['conv_mat_1y'] = data['conv_mat_1y'].apply(lambda x: np.array(eval(x)))
    data['conv_mat_2y'] = data['conv_mat_2y'].apply(lambda x: np.array(eval(x)))
    data['conv_mat_3y'] = data['conv_mat_3y'].apply(lambda x: np.array(eval(x)))
    data['jy_seq'] = data['jy_seq'].apply(lambda x: np.array(eval(x)))
    data['ipv_seq'] = data['ipv_seq'].apply(lambda x: np.array(eval(x)))
    data['demand_seq'] = data['demand_seq'].apply(lambda x: np.array(eval(x)))

    # Split the combined dataset into train and pred data
    train_data, pred_data = data[data['tag'] == 'train'], data[data['tag'] == 'pred']
    train_data.drop(['event_name', 'tag'], axis=1, inplace=True)
    event_name_list = pred_data['event_name'].tolist()
    pred_shid_list = pred_data['shid'].tolist()
    pred_data.drop(['event_name', 'tag'], axis=1, inplace=True)


    return train_data, pred_data, static_feature_dict, dense_feature_dict, event_name_list, pred_shid_list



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
