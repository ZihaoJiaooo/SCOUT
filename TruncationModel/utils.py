from odps_io import table_reader
import numpy as np
import torch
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



def odps_table_reader(table_name):
    table_train = table_name.split(',')[0]
    table_pred = table_name.split(',')[1]
    print(table_pred, table_train)
    train_df = table_reader(table_train, ['query', 'shid', 'rs', 'ipv_28d', 'ipv_uv_28d', 'book_ord_cnt_28d', 'book_jys_28d', 'check_label_30d_count', 'check_label_30d_max','check_label_30d_avg', 'check_label_30d_med', 'label', 'rk'], 10000)

    for col in train_df.columns:
        if col in ['query', 'shid']:
            train_df[col] = train_df[col].astype(int)
        elif col in ['rs', 'ipv_28d', 'ipv_uv_28d', 'book_ord_cnt_28d', 'book_jys_28d', 'check_label_30d_count', 'check_label_30d_max', 'check_label_30d_avg', 'check_label_30d_med', 'label']:
            train_df[col] = train_df[col].astype(float)


    pred_df = table_reader(table_pred, ['query', 'shid', 'rs', 'ipv_28d', 'ipv_uv_28d', 'book_ord_cnt_28d', 'book_jys_28d', 'check_label_30d_count', 'check_label_30d_max', 'check_label_30d_avg', 'check_label_30d_med', 'rk', 'event_name'], 10000)




    for col in pred_df.columns:
        if col in ['query', 'shid']:
            pred_df[col] = pred_df[col].astype(int)
        elif col in ['event_name']:
            pred_df[col] = pred_df[col].apply(lambda x: x.decode("utf-8"))
        elif col in ['rs', 'ipv_28d', 'ipv_uv_28d', 'book_ord_cnt_28d', 'book_jys_28d', 'check_label_30d_count', 'check_label_30d_max','check_label_30d_avg', 'check_label_30d_med', 'label']:
            pred_df[col] = pred_df[col].astype(float)

    train_df.fillna(value=0.0, inplace=True)
    pred_df.fillna(value=0.0, inplace=True)
    return train_df, pred_df





