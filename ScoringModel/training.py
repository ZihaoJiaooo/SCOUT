from odps_io import save_model
import torch
import torch.nn as nn

from run import args


def train_model(model, train_loader, epoch, optimizer):
    # loss_function = nn.BCEWithLogitsLoss(reduction='mean')
    loss_function = nn.BCELoss()
    # use GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).float()
    print("start model training ...")
    # train
    for i in range(epoch):
        total_loss, batch_count = 0, 0
        for idx, (x, y, conv_fea, seq_fea, x_retrive, y_retrive, conv_retrive, seq_retrive) in enumerate(train_loader):
            x, y, conv_fea, seq_fea, x_retrive, y_retrive, conv_retrive, seq_retrive = x.to(device), y.type(torch.LongTensor).to(device), conv_fea.float().to(device), seq_fea.float().to(device), x_retrive.to(device), y_retrive.type(torch.LongTensor).to(device), conv_retrive.float().to(device), seq_retrive.float().to(device)

            predict = model(x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive)
            # loss_classification = loss_function(predict, y.unsqueeze(1).float())
            loss_classification = loss_function(predict, y.float())

            cross_label = x_retrive.flatten() == y.reshape(-1, 1).repeat(1, 10).flatten()
            pos_cross_label = torch.ones(y.shape).type(torch.bool).flatten()
            pos_cross_label = pos_cross_label.to(device)
            cross_label = torch.cat([pos_cross_label.reshape(-1, 1), cross_label.reshape(-1, 10)], dim=1).flatten()

            x_search_layer = torch.cat(
                [conv_retrive.unsqueeze(1), x_search_layer.reshape(x_search_layer.shape[0] // 10, 10, -1)], dim=1)
            x_search_layer = torch.flatten(x_search_layer, start_dim=0, end_dim=1)
            x_layer_repeat = x.repeat(1, 11)
            x_layer_repeat = x_layer_repeat.reshape(-1, x_layer_repeat.shape[-1] // 11)
            dist = torch.sqrt(torch.sum((x_layer_repeat - x_search_layer) ** 2, dim=1)).view(-1)

            if args.cross_loss == 'exp':
                tr_loss2_tmp = torch.exp(torch.clamp(torch.sum(x_retrive), 0, 1)) / torch.exp(
                    torch.clamp(- torch.sum((cross_label.float() - 1) * torch.sum(x_search_layer, dim=-1)), 0, 1))
                tr_loss2 = -torch.log(torch.clamp(tr_loss2_tmp, 0.01, 0.99))
            elif args.cross_loss == 'exp_dist':
                tao = 1
                cross_label = torch.masked_fill(cross_label.float(), ~cross_label, -1e7)
                tr_loss2_tmp = torch.sum(torch.exp(dist * cross_label / tao)) / (
                            torch.sum(torch.exp(dist / tao)) + 1e-7)
                tr_loss2 = -torch.log(torch.clamp(tr_loss2_tmp, 0.01, 0.99))
            elif args.cross_loss == 'dist':
                tr_loss2 = torch.mean(dist * cross_label.float() + dist * (cross_label.float() - 1))
                tr_loss2 = max(tr_loss2, 0.)



            loss = loss_classification + 0.5*tr_loss2



            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss)
            batch_count += 1

        print(
            "Epoch %d train loss %.3f" % (
                i + 1, total_loss / batch_count))


