import torch
import torch.nn as nn
from truncation_model import AttnCutLoss, Metric
import numpy as np


def train_model(model, train_loader, epoch, optimizer):
    loss_function = AttnCutLoss()
    # use GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).float()
    print("start model training ...")


    # train
    for i in range(epoch):
        total_loss, batch_count, epoch_f1, epoch_k = 0, 0, 0, 0
        for idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            predict = model(x)
            loss = loss_function(predict, y)


            # calculate related metrics
            predictions = predict.detach().cpu().squeeze().numpy()
            k_s = np.argmax(predictions, axis=1) + 1
            y_train = y.data.cpu().numpy()
            f1, recall = Metric.f1(y_train, k_s)
            f1 = f1 * 0.75
            # recall constraint



            epoch_k += sum(k_s)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss)
            epoch_f1 += f1
            # epoch_dcg += dcg
            batch_count += 1

        train_loss, train_f1 = total_loss / batch_count, epoch_f1 / batch_count
        print(
            "Epoch %d train loss %.3f f1 %.3f epoch k %d" % (
                i + 1, total_loss, train_f1, epoch_k))


