import numpy as np
import common_io
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def pred_write_odps(model, pred_dataloader, output_table, event_name_list, pred_shid_list):


    model.to(device).float()
    model.eval()
    is_ka_predict, jy_pred_res = [], []
    writer = common_io.table.TableWriter(output_table)

    for idx, (x, _, conv_fea, seq_fea, x_retrive, y_retrive, conv_retrive, seq_retrive) in enumerate(pred_dataloader):
        x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive = x.to(device), conv_fea.float().to(device), seq_fea.float().to(device), x_retrive.to(device), conv_retrive.float().to(device), seq_retrive.float().to(device)

        # predict = model(conv_fea)
        predict = model(x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive)
        is_ka_predict += list(predict.squeeze().cpu().detach().numpy())


    table_result = np.concatenate((np.array(event_name_list).reshape(-1, 1), np.array(pred_shid_list).reshape(-1, 1),
                                   np.array(is_ka_predict).reshape(-1, 1)), axis=1)
    writer.write(table_result, tuple(range(3)))
    writer.close()



