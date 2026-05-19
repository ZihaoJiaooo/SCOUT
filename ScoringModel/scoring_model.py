import torch
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TemporalPatternAttention(nn.Module):

    def __init__(self, filter_size, filter_num, attn_len, attn_size):
        super(TemporalPatternAttention, self).__init__()
        self.filter_size = filter_size
        self.filter_num = filter_num
        self.feat_size = attn_size - self.filter_size + 1  # hidden_size
        self.conv = nn.Conv2d(1, filter_num, (attn_len, filter_size))
        self.linear1 = nn.Linear(attn_size, filter_num)
        self.linear2 = nn.Linear(attn_size + self.filter_num, attn_size)
        self.relu = nn.ReLU()

    def forward(self, H, ht):  # H:(batch_size, 1, obs_len-1, hidden_size) ht:(batch_size, hidden_size)
        _, channels, _, attn_size = H.size()
        conv_vecs = self.conv(H)  # (batch_size, filter_num, 1, hidden_size)
        conv_vecs = conv_vecs.view(-1, self.feat_size, self.filter_num)  # (batch_size, hidden_size, filter_num)
        conv_vecs = self.relu(conv_vecs)  # (batch_size, hidden_size, filter_num)

        # score function
        htt = self.linear1(ht)  # (batch_size, filter_num)
        htt = htt.view(-1, self.filter_num, 1)  # (batch_size, filter_num, 1)
        s = torch.bmm(conv_vecs, htt)  # (batch_size, hidden_size, 1)      torch.Size([2048, 30, 16]) torch.Size([1024, 16, 1])   torch.Size([2048, 32, 32]) torch.Size([1024, 32, 1])

        alpha = torch.sigmoid(s)  # (batch_size, hidden_size, 1)
        v = torch.bmm(conv_vecs.view(-1, self.filter_num, attn_size), alpha).view(-1,
                                                                                  self.filter_num)  # (batch_size, filter_num)

        concat = torch.cat([ht, v], dim=1)  # (batch_size, hidden_size+filter_num)
        new_ht = self.linear2(concat)  # (batch_size, hidden_size)
        return new_ht


class TPALSTM(nn.Module):

    def __init__(self, input_size, hidden_size, obs_len, n_layers):
        super(TPALSTM, self).__init__()
        self.hidden = nn.Linear(input_size, hidden_size)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(hidden_size, hidden_size, n_layers, bias=True, batch_first=True)  # output (batch_size, obs_len, hidden_size)
        self.hidden_size = hidden_size
        self.filter_num = 32
        self.filter_size = 1
        self.attention = TemporalPatternAttention(self.filter_size, self.filter_num, obs_len - 1, hidden_size)
        self.n_layers = n_layers

    def forward(self, x):
        batch_size, obs_len, features_size = x.shape  # (batch_size, obs_len, features_size)
        xconcat = self.hidden(x)  # (batch_size, obs_len, hidden_size)

        H = torch.zeros(batch_size, obs_len - 1, self.hidden_size).to(device)  # (batch_size, obs_len-1, hidden_size)
        ht = torch.zeros(self.n_layers, batch_size, self.hidden_size).to(device)  # (num_layers, batch_size, hidden_size)
        ct = ht.clone()
        for t in range(obs_len):
            xt = xconcat[:, t, :].view(batch_size, 1, -1)  # (batch_size, 1, hidden_size)
            out, (ht, ct) = self.lstm(xt, (ht, ct))  # ht size (num_layers, batch_size, hidden_size)
            htt = ht[-1, :, :]  # (batch_size, hidden_size)
            if t != obs_len - 1:
                H[:, t, :] = htt
        H = self.relu(H)  # (batch_size, obs_len-1, hidden_size)


        # reshape hidden states H
        H = H.view(batch_size, 1, obs_len - 1, self.hidden_size)  # (batch_size, 1, obs_len-1, hidden_size)
        new_ht = self.attention(H, htt)  # (batch_size, hidden_size)
        return new_ht



















class Periodic_Pattern_Extraction_Module(nn.Module):
    def __init__(self, cate_feature_dict, dense_feature_dict, output_size, emb_dim=128):
        super(Periodic_Pattern_Extraction_Module, self).__init__()
        self.two_axis_conv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=3, kernel_size=3, stride=1, padding=1),
            # nn.ReLU(),
            nn.ELU(),
            nn.MaxPool2d(kernel_size=2, stride=1),
            nn.Flatten(),
        )
        self.event_conv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=1, kernel_size=(1, 7), stride=1, padding=2),
            # nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2), stride=1),
            nn.Flatten(),
            nn.ELU()
        )
        self.position_conv = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=1, kernel_size=(7, 1), stride=1, padding=2),
            # nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2), stride=1),
            nn.Flatten(),
            nn.ELU()
        )
        self.activation_func = nn.ReLU()
        self.hidden_size = 108
        self.hidden_size_event = 40
        self.hidden_size_position = 40

        self.cate_feature_dict = cate_feature_dict
        self.dense_feature_dict = dense_feature_dict
        self.embedding_dim = emb_dim
        self.output_dim = output_size
        # embedding初始化
        cate_feature_nums = 0
        for cate, num in self.cate_feature_dict.items():
            if num[0] > 1:
                cate_feature_nums += 1
                setattr(self, cate, nn.Embedding(num[0], emb_dim))
        # input_size = emb_dim * cate_feature_nums + (len(self.dense_feature_dict)) + self.output_dim
        # input_size = len(self.dense_feature_dict) + self.output_dim
        input_size = self.output_dim * 2 + self.hidden_size + self.hidden_size_position + self.hidden_size_event

        # self.gru = nn.GRU(3,    # channels
        #                   self.output_dim,
        #                   1,    # layers
        #                   batch_first=True)
        self.TPAL = TPALSTM(input_size=3, hidden_size=32, obs_len=31, n_layers=1)

        self.bn_dense = nn.BatchNorm1d(input_size)
        self.fc1 = nn.Linear(input_size, self.embedding_dim)
        self.fc2 = nn.Linear(self.embedding_dim, self.output_dim)
        self.dense_mlp = MLP(len(self.dense_feature_dict), self.output_dim, dropout=0.8)


    def forward(self, x, conv_fea, seq_fea, is_retrival=False):
        if is_retrival:
            x = x.reshape(-1, len(self.dense_feature_dict))
            conv_fea = conv_fea.reshape(-1, 3, 7, 7)#.permute(0, 3, 2, 1)
            seq_fea = seq_fea.reshape(-1, 31, 3)
        else:
            conv_fea = conv_fea
            seq_fea = seq_fea.permute(0, 2, 1)

        cate_embed_list, dense_fea_list = list(), list()
        # for cate_feature, num in self.cate_feature_dict.items():
        #     cate_embed_list.append(getattr(self, cate_feature)(x[:, num[1]].long()))
        for dense_feature, num in self.dense_feature_dict.items():
            dense_fea_list.append(x[:, num[1]].unsqueeze(1))
        # cate_embed = torch.cat(cate_embed_list, axis=1)
        dense_input = torch.cat(dense_fea_list, axis=1)
        dense_representation = self.dense_mlp(dense_input.float())
        # _, h = self.gru(seq_fea)  # b, l, c
        seq_representation = self.TPAL(seq_fea)   # b, hidden_size
        # seq_representation = h[-1, :, :]

        out_two_axis = self.two_axis_conv(conv_fea)
        out_event_axis = self.event_conv(conv_fea)
        out_position_axis = self.position_conv(conv_fea)

        concatenate_representation = torch.cat([dense_representation, seq_representation, out_event_axis, out_position_axis, out_two_axis ], 1).float()
        print(concatenate_representation.shape)
        mlp_out = self.bn_dense(concatenate_representation)
        mlp_out = self.fc1(mlp_out)
        mlp_out = self.activation_func(mlp_out)
        mlp_out = self.fc2(mlp_out)

        return mlp_out








class Encoder(torch.nn.Module):
    def __init__(self, cate_feature_dict, dense_feature_dict, emb_dim=128):
        super(Encoder, self).__init__()
        # params
        self.cate_feature_dict = cate_feature_dict
        self.dense_feature_dict = dense_feature_dict
        self.embedding_dim = emb_dim
        self.output_dim = 32
        self.module = Periodic_Pattern_Extraction_Module(self.cate_feature_dict, self.dense_feature_dict, self.output_dim, self.embedding_dim)


    def forward(self, x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive):
        target_output = self.module(x, conv_fea, seq_fea, is_retrival=False)    # [b, hidden]
        retrive_output = self.module(x_retrive, conv_retrive, seq_retrive, is_retrival=True)  # [b*k, hidden]
        # retrive_output = retrive_output.unfold(0, 10, 10).permute(0, 2, 1)  # [b, field, hidden], field is num of retrived instances
        retrive_output = retrive_output.unfold(0, 4, 4).permute(0, 2, 1)  # [b, field, hidden], field is num of retrived instances

        return target_output, retrive_output







class FMLayer(nn.Module):
    def __init__(self, num_field):
        super(FMLayer, self).__init__()
        self.num_field = num_field
        self.indices = torch.triu_indices(self.num_field, self.num_field, 1)
        self.output_dim = (num_field * (num_field - 1)) // 2

    def forward(self, x):
        # x: B x k x d, inter: B x k x k
        inter = torch.matmul(x, x.transpose(-2, -1))
        return inter[:, self.indices[0], self.indices[1]].view(inter.size(0), -1)


class MLP(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.0):
        super(MLP, self).__init__()
        self.trunc1 = nn.Sequential(
            nn.BatchNorm1d(in_features),
            nn.Linear(in_features, in_features),
            nn.ReLU(),
            nn.Dropout(p=dropout),
        )
        self.trunc2 = nn.Sequential(
            nn.Linear(in_features, out_features)
        )

    def forward(self, x):
        tmp = self.trunc1(x)
        output = self.trunc2(tmp)
        return output



class Decoder(torch.nn.Module):
    def __init__(self, emb_dim=128, num_fields=4):
        super(Decoder, self).__init__()

        self.embedding_dim = emb_dim
        self.encoder_output_dim = 32
        self.attn = nn.Linear(self.encoder_output_dim, self.encoder_output_dim, bias=False)
        # self.fm = FMLayer(num_fields + 1)
        self.mlp = MLP(self.encoder_output_dim * 2, 1, dropout=0.8)
        # self.l_pnn = MLP(375, self.encoder_output_dim, dropout=0.8)
        # self.l_pnn = nn.Linear(96, 32)

    def forward(self, target_representation, retrived_representation):
        logits = torch.matmul(self.attn(target_representation).unsqueeze(1), retrived_representation.transpose(-2, -1)).squeeze()
        attn_weights = torch.softmax(logits, dim=-1)
        attn_weights = attn_weights.unsqueeze(-1)  # batch_size*K*1
        weighted_ret = (attn_weights * retrived_representation).sum(dim=1)  # batch_size*encoder_out_dim

        # fm_out = self.fm(retrived_representation)   # b, 55
        # # retrived_representation.flatten(1).shape # b, 320
        # ret_fm = self.l_pnn(torch.cat([retrived_representation.flatten(1), fm_out], dim=1))


        final_input = torch.cat([
            target_representation,      # b, 32
            weighted_ret,               # b, 32
            # ret_fm                      # b, 32
        ], dim=-1)


        output= self.mlp(final_input)
        output = torch.sigmoid(output.view(-1))
        return output








class ScoringModel(torch.nn.Module):
    def __init__(self, cate_feature_dict, dense_feature_dict, emb_dim=128):
        super(ScoringModel, self).__init__()

        self.cate_feature_dict = cate_feature_dict
        self.dense_feature_dict = dense_feature_dict
        self.embedding_dim = emb_dim
        self.encoder = Encoder(self.cate_feature_dict, self.dense_feature_dict, self.embedding_dim)
        self.decoder = Decoder(self.embedding_dim, num_fields=4)


    def forward(self, x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive):
        target_output, retrive_output = self.encoder(x, conv_fea, seq_fea, x_retrive, conv_retrive, seq_retrive)
        pred = self.decoder(target_output, retrive_output)
        return pred






