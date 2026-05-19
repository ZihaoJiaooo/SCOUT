from odps_io import table_reader
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from random import sample


class LogScaler:
    def __init__(self):
        pass

    def fit_transform(self, y):
        return np.log1p(y)

    def inverse_transform(self, y):
        return np.expm1(y)

    def transform(self, y):
        return np.log1p(y)


dense_columns = ['ipv_1d', 'ipv_3d', 'ipv_7d', 'ipv_14d', 'ipv_28d', 'ipv_uv_1d', 'ipv_uv_3d',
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
                 'acc_label_60d', 'acc_demand_7d', 'acc_demand_15d', 'acc_demand_30d', 'acc_demand_45d',
                 'acc_demand_60d'
                 ]

shid = ['shid']

category_columns = ['city_id', 'province_id', 'business_id', 'geohash5', 'geohash4', 'geohash3', 'star', 'brand_type',
                    'hotel_qua_type', 'hotel_pop_type']

sequential_columns = ['jy_seq', 'ipv_seq', 'demand_seq']

conv_columns = ['conv_mat_1y', 'conv_mat_2y', 'conv_mat_3y']

competitive_hotel_columns = ['competitive_hotel_list']

label = ['label']


def odps_table_reader(table_name):
    table_train = table_name.split(',')[0]
    table_pred = table_name.split(',')[1]
    print(table_pred, table_train)
    colnames = shid + category_columns + dense_columns + conv_columns + sequential_columns + competitive_hotel_columns + label
    feature_df = table_reader(table_train, colnames, 10000)

    for col in feature_df.columns:
        if col in ['shid', 'label', 'city_id', 'province_id', 'business_id', 'star', 'brand_type']:
            feature_df[col] = feature_df[col].astype(int)
        elif col in ['geohash5', 'geohash4', 'geohash3', 'hotel_qua_type', 'hotel_pop_type', 'jy_seq', 'ipv_seq',
                     'demand_seq', 'conv_mat_1y', 'conv_mat_2y', 'conv_mat_3y', 'competitive_hotel_list']:
            feature_df[col] = feature_df[col].apply(lambda x: x.decode("utf-8"))
        elif col in dense_columns:
            feature_df[col] = feature_df[col].astype(float)

    pred_df = table_reader(table_pred, ['event_name', 'shid', 'city_id', 'province_id', 'business_id', 'geohash5',
                                        'geohash4', 'geohash3', 'star', 'brand_type', 'hotel_qua_type',
                                        'hotel_pop_type',
                                        'ipv_1d', 'ipv_3d', 'ipv_7d', 'ipv_14d', 'ipv_28d', 'ipv_uv_1d', 'ipv_uv_3d',
                                        'ipv_uv_7d', 'ipv_uv_14d', 'ipv_uv_28d',
                                        'book_ord_cnt_1d', 'book_ord_cnt_3d', 'book_ord_cnt_7d', 'book_ord_cnt_14d',
                                        'book_ord_cnt_28d',
                                        'book_uv_1d', 'book_uv_3d', 'book_uv_7d', 'book_uv_14d', 'book_uv_28d',
                                        'book_jys_1d', 'book_jys_3d',
                                        'book_jys_7d', 'book_jys_14d', 'book_jys_28d', 'book_amt_1d', 'book_amt_3d',
                                        'book_amt_7d',
                                        'book_amt_14d', 'book_amt_28d', 'check_label_7d_max', 'check_label_7d_avg',
                                        'check_label_7d_med', 'check_label_7d_min',
                                        'check_label_7d_count', 'check_label_14d_max', 'check_label_14d_avg',
                                        'check_label_14d_med', 'check_label_14d_min', 'check_label_14d_count',
                                        'check_label_30d_max', 'check_label_30d_avg', 'check_label_30d_med',
                                        'check_label_30d_min',
                                        'check_label_30d_count', 'book_label_7d_max', 'book_label_7d_avg',
                                        'book_label_7d_med',
                                        'book_label_7d_min', 'book_label_7d_count',
                                        'book_label_14d_max', 'book_label_14d_avg', 'book_label_14d_med',
                                        'book_label_14d_min', 'book_label_14d_count', 'book_label_30d_max',
                                        'book_label_30d_avg',
                                        'book_label_30d_med', 'book_label_30d_min', 'book_label_30d_count',
                                        'acc_label_7d', 'acc_label_15d',
                                        'acc_label_30d', 'acc_label_45d', 'acc_label_60d', 'acc_demand_7d',
                                        'acc_demand_15d', 'acc_demand_30d', 'acc_demand_45d', 'acc_demand_60d',
                                        'conv_mat_1y', 'conv_mat_2y', 'conv_mat_3y',
                                        'jy_seq', 'ipv_seq', 'demand_seq',
                                        'competitive_hotel_list'
                                        ], 10000)

    for col in pred_df.columns:
        if col in ['shid', 'city_id', 'province_id', 'business_id', 'star', 'brand_type']:
            pred_df[col] = pred_df[col].astype(int)
        elif col in ['event_name', 'geohash5', 'geohash4', 'geohash3', 'hotel_qua_type', 'hotel_pop_type',
                     'conv_mat_1y', 'conv_mat_2y', 'conv_mat_3y', 'jy_seq', 'ipv_seq', 'demand_seq',
                     'competitive_hotel_list']:
            pred_df[col] = pred_df[col].apply(lambda x: x.decode("utf-8"))
        elif col in dense_columns:
            pred_df[col] = pred_df[col].astype(float)

    feature_df.fillna(value=0.0, inplace=True)
    pred_df.fillna(value=0.0, inplace=True)
    return feature_df, pred_df


def competitive_shid2idx(df):
    shid_index = {y: x for x, y in df['shid'].to_dict().items()}
    df['competitive_hotel_list'] = df['competitive_hotel_list'].str.split(',')
    tmp_shid_list = df['shid'].astype(str).to_list()
    for idx, row in df.iterrows():
        if row['competitive_hotel_list'] == ['']:
            # 如果一个shid没有竞争酒店，即数据中这个样本竞争酒店是none; 先补全，在转换idx
            sampled_comp_hotel = sample(tmp_shid_list, 10)
            for i, comp_shid in enumerate(sampled_comp_hotel):
                sampled_comp_hotel[i] = shid_index[int(comp_shid)]
            df.at[idx, 'competitive_hotel_list'] = sampled_comp_hotel
        else:
            competitive_hotel_cnt = len(row['competitive_hotel_list'])
            if competitive_hotel_cnt < 10:
                new_comp_hotel = sample(tmp_shid_list, 10 - competitive_hotel_cnt)
                row['competitive_hotel_list'].extend(new_comp_hotel)
            for i, comp_shid in enumerate(row['competitive_hotel_list']):
                row['competitive_hotel_list'][i] = shid_index[int(comp_shid)]
    # competitive_pair_dict = df['competitive_hotel_list'].to_dict()
    competitive_pair_dict = df['competitive_hotel_list'].apply(lambda x: x[:4]).to_dict()

    return competitive_pair_dict





