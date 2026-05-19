import torch
import argparse
from data_processing import data_preparation
from truncation_model import AttnCut
from training import train_model
from utils import odps_table_reader
from predicting import pred_write_odps
import numpy as np



parser = argparse.ArgumentParser(description='manual to this script')
parser.add_argument("--tables", type=str, default="", help="")
parser.add_argument("--outputs", type=str, default="", help="")
args = parser.parse_args()

print('the args: ', args)


static_feature_dict = {}


if __name__ == '__main__':

    learn_rate = 0.001
    epoch = 5

    # process data and creat dataloader
    train_df, pred_df = odps_table_reader(args.tables)
    train_dataloader = data_preparation(train_df, method='train')




    # train model
    model = AttnCut()
    print("Successfully initialize model. ")
    optimizer = torch.optim.Adam(model.parameters(), lr=learn_rate)
    # scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.8)
    train_model(model, train_dataloader, epoch, optimizer)





    # predicting and writing result table
    print("Start processing pred data...")
    pred_dataloader = data_preparation(pred_df, method='pred')


    print("Start inference process...")
    pred_write_odps(model, pred_dataloader, args.outputs)

    print('End.')

    torch.cuda.empty_cache()
