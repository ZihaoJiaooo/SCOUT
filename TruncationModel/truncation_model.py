import torch.nn as nn
import torch as t
import math
import numpy as np
from sklearn import metrics


DCG_coef_500 = [math.log(j+2, 2) for j in range(500)]


class AttnCut(nn.Module):
    def __init__(self, input_size: int = 3, d_model: int = 256, n_head: int = 4, num_layers: int = 1,
                 dropout: float = 0.4):
        super(AttnCut, self).__init__()
        self.encoding_layer = nn.LSTM(input_size=input_size, hidden_size=128, num_layers=2, batch_first=True,
                                      bidirectional=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_head, dropout=dropout)
        self.attention_layer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decison_layer = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=1),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.encoding_layer(x)[0]
        x = self.attention_layer(x)
        x = self.decison_layer(x)
        return x




class AttnCut_Recall_Constrain(nn.Module):
    def __init__(self, input_size: int = 3, d_model: int = 256, n_head: int = 4, num_layers: int = 1,
                 dropout: float = 0.4, num_classes: int = 5):
        super(AttnCut_Recall_Constrain, self).__init__()
        self.encoding_layer = nn.LSTM(input_size=input_size, hidden_size=128, num_layers=2, batch_first=True,
                                      bidirectional=True)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=n_head, dropout=dropout)
        self.attention_layer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decison_layer = nn.Sequential(
            nn.Linear(in_features=d_model, out_features=num_classes),
            nn.Softmax(dim=1)
        )

    def forward(self, x):
        x = self.encoding_layer(x)[0]
        x = self.attention_layer(x)
        x = self.decison_layer(x)
        return x








class AttnCutLoss(nn.Module):

    def __init__(self, metric: str = 'f1', tau: float = 0.95):
        super(AttnCutLoss, self).__init__()
        self.metric = metric
        self.tau = tau

    def forward(self, output: t.Tensor, labels: t.Tensor):
        r = t.ones_like(output.squeeze(2))
        if self.metric == 'f1':
            for i in range(r.shape[0]):
                for j in range(r.shape[1]):
                    r[i][j] = Metric_for_Loss.f1(labels[i], j + 1)
        else:
            for i in range(r.shape[0]):
                for j in range(r.shape[1]):
                    r[i][j] = Metric_for_Loss.dcg(labels[i], j + 1)
        q = t.exp(r.div(self.tau))
        norm_factor = t.sum(q, axis=1).unsqueeze(dim=1)
        q = q.div(norm_factor)

        output = t.log(output.squeeze())
        loss_matrix = output.mul(q)
        return -t.sum(loss_matrix).div(output.shape[0])


class Metric_for_Loss:
    """通过前k个doc进行metric计算，k应该已经是数目了，而非坐标
    """

    def __init__(self) -> None:
        pass

    @classmethod
    def f1(cls, label: t.Tensor, k: int):
        N_D = t.sum(label)
        count = t.sum(label[:k])
        p_k = count.div(k)
        r_k = count.div(N_D) if N_D != 0 else t.tensor(0)
        return p_k.mul(r_k).mul(2).div(p_k.add(r_k)) if p_k.add(r_k) != 0 else t.tensor(0)

    @classmethod
    def dcg(cls, label: t.Tensor, k: int, penalty: int = -1):
        rele = (label[:k] == 1.).float()
        irre = (label[:k] != 1.).float()
        dcg_coef = t.tensor(DCG_coef_500[:k])
        value = rele.div(dcg_coef).add(irre.div(dcg_coef).mul(penalty)).sum()
        # for i in range(k):
        #     value = value.add(1 / math.log(i+2, 2)) if label[i] == 1 else value.add(penalty / math.log(i+2, 2))
        return value


class Metric:
    """通过前k个doc进行metric计算，k应该已经是数目了，而非坐标
    """

    def __init__(self):
        pass

    @classmethod
    def f1(cls, labels: np.array, k_s: list):
        N_D = np.sum(labels, axis=1)
        p_k, r_k, results = [], [], []
        for i in range(len(labels)):
            count = np.sum(labels[i, :k_s[i]])
            p_k.append((count / k_s[i]))
            r_k.append((count / N_D[i]) if N_D[i] != 0 else 0)
            results.append((2 * p_k[-1] * r_k[-1] / (p_k[-1] + r_k[-1])) if p_k[-1] + r_k[-1] != 0 else 0)
        return np.mean(results), np.mean(r_k)

    @classmethod
    def dcg(cls, labels: np.array, k_s: list, penalty=-1):
        results = []
        for i in range(len(labels)):
            label = labels[i, :k_s[i]]
            dcg_coef = DCG_coef_500[:k_s[i]]
            rele = (label == 1).astype(float)
            irre = (label != 1).astype(float)
            value = (rele / dcg_coef + penalty * irre / dcg_coef).sum()
            # for j in range(k_s[i]):
            #     value += (1 / math.log(j+2, 2)) if x[j] else (penalty / math.log(j+2, 2))
            results.append(value)
        return np.mean(results)

    @classmethod
    def taskr_metric(cls, labels: np.array, predictions: np.array):
        """计算重排任务的metric，使用排序学习中常用的DCG（F1在全序列场景下无意义）

        Args:
            labels (np.array): labels
            predictions (np.array): 模型输出

        Returns:
            float: DCG
        """
        DCG_batch = []
        for sample_pred, sample_label in zip(predictions, labels):
            DCG_sample = 0
            sort_index = np.argsort(-sample_pred)
            for i, origin_index in enumerate(sort_index):
                DCG_sample += ((1 / math.log2(i + 2)) if sample_label[origin_index] else (-1 / math.log2(i + 2)))
            DCG_batch.append(DCG_sample)
        return np.mean(DCG_batch)

    @classmethod
    def taskc_metric(cls, labels: np.array, predictions: np.array):
        """计算分类任务的metric，使用AUC

        Args:
            labels (np.array): labels
            predictions (np.array): 模型输出

        Returns:
            float: 整个batch docs的AUC
        """
        tmp_auc, count_auc = 0, 0
        for i in range(labels.shape[0]):
            if sum(labels[i]) == 0 or sum(labels[i]) == len(labels[i]): continue
            tmp_auc += metrics.roc_auc_score(y_true=labels[i], y_score=predictions[i])
            count_auc += 1
        return tmp_auc / count_auc