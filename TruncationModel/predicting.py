import numpy as np
import common_io
import torch


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



def pred_write_odps(model, pred_dataloader, output_table):


    model.to(device).float()
    model.eval()
    truncate_k_list, qid_list = [], []
    writer = common_io.table.TableWriter(output_table)

    batch_idx = 1
    for idx, (x, _) in enumerate(pred_dataloader):
        x = x.to(device)

        predict = model(x)
        predictions = predict.detach().cpu().squeeze().numpy()
        k_s = np.argmax(predictions, axis=1) + 1
        k_s = [int(x * 0.75) for x in k_s]
        truncate_k_list += list(k_s)
        qid_list += list(range(batch_idx, batch_idx + len(k_s), 1))
        batch_idx += len(k_s)

    table_result = np.concatenate((np.array(qid_list).reshape(-1, 1), np.array(truncate_k_list).reshape(-1, 1)), axis=1)
    writer.write(table_result, tuple(range(2)))
    writer.close()



