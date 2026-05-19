import common_io
from pandas import DataFrame
import math
import torch
import os



def table_reader(table_path, columns, batch_size=100000):
    """
    一次将odps table全部读取成pandas dataframe返回
    """
    reader = common_io.table.TableReader(
        table_path,
        num_threads=20,
        capacity=batch_size
    )
    row_count = reader.get_row_count()
    num_batches = math.ceil(row_count / batch_size)
    cnt = 0
    records = None
    while cnt < num_batches:
        record = reader.read(batch_size) if cnt < num_batches - 1 else reader.read(batch_size,
                                                                                   allow_smaller_final_batch=True)
        if records is None:
            records = DataFrame(record, columns=columns)
        else:
            temp = DataFrame(record, columns=columns)
            records = records.append(temp, ignore_index=True)
        cnt += 1

    reader.close()
    print('   ----finish reading data from', table_path)
    return records





def save_model(net, model_path):
    # save entire model
    save_path = '/data/oss_bucket_0/' + model_path
    if os.path.exists(save_path):
        os.remove(save_path)
    torch.save(net, save_path)


def load_model(model_path, model, device):
    path = '/data/oss_bucket_0/' + model_path
    if not os.path.exists(path):
        return None
    model.load_state_dict(torch.load(path, map_location=device))
    return model
