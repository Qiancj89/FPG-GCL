import torch
import torch.nn as nn
import torch.nn.functional as F


class FuzzyPrototypeLayer(nn.Module):
    """
    可学习模糊原型层：
    计算特征在 K 个病害演化原型上的连续软隶属度分布 (mu: [B, K])
    """
    def __init__(self, feat_dim: int, num_prototypes: int, init_temp: float = 0.10):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.prototypes = nn.Parameter(torch.empty(num_prototypes, feat_dim))
        nn.init.orthogonal_(self.prototypes)
        self.log_temp = nn.Parameter(torch.tensor(init_temp).log())

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_norm = F.normalize(x, p=2, dim=-1)
        proto_norm = F.normalize(self.prototypes, p=2, dim=-1)
        temp = torch.clamp(self.log_temp.exp(), min=0.02, max=1.0)

        logits = torch.matmul(x_norm, proto_norm.T) / temp
        log_membership = F.log_softmax(logits, dim=-1)
        membership = log_membership.exp()
        return x_norm, membership, log_membership


class FuzzyPrototypeGraphReasoning(nn.Module):
    """
    图像条件引导的原型图推理层（修复单 Token 注意力退化）：
    以 K 个原型作为图节点，利用当前图像的模糊隶属度先验动态调制原型间消息传递边权重，
    并将聚合后的原型图上下文以残差形式回注到图像表征中。
    """
    def __init__(self, feat_dim: int, num_prototypes: int, edge_temp: float = 0.20, dropout: float = 0.1):
        super().__init__()
        self.num_prototypes = num_prototypes
        self.edge_temp = edge_temp

        self.message_proj = nn.Linear(feat_dim, feat_dim)
        self.node_norm = nn.LayerNorm(feat_dim)
        self.readout_proj = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, feat_dim)
        )
        self.out_norm = nn.LayerNorm(feat_dim)
        # 可学习残差门控缩放系数
        self.res_scale = nn.Parameter(torch.tensor(0.25))
        self.register_buffer("diag_mask", torch.eye(num_prototypes, dtype=torch.bool), persistent=False)

    def forward(
        self,
        z_norm: torch.Tensor,
        prototypes: torch.Tensor,
        membership: torch.Tensor,
        log_membership: torch.Tensor
    ) -> torch.Tensor:
        proto_norm = F.normalize(prototypes, p=2, dim=-1)  # [K, D]

        # 1. 原型间静态语义亲和度 [K, K]，屏蔽自环确保注意力在 K-1 个邻接原型上竞争
        static_affinity = torch.matmul(proto_norm, proto_norm.T) / self.edge_temp
        static_affinity = static_affinity.masked_fill(self.diag_mask, float("-inf"))

        # 2. 图像条件模糊门控先验：源节点 j 的隶属度越高，向目标节点 i 传递消息的边权重越大 [B, K, K]
        edge_logits = static_affinity.unsqueeze(0) + log_membership.unsqueeze(1)
        adj_weights = F.softmax(edge_logits, dim=-1)  # [B, K, K]，Softmax 作用于 K 个原型节点

        # 3. 原型图消息传递与节点更新 [B, K, D]
        messages = self.message_proj(proto_norm)  # [K, D]
        aggregated = torch.matmul(adj_weights, messages)  # [B, K, D]
        updated_nodes = self.node_norm(proto_norm.unsqueeze(0) + aggregated)

        # 4. 按当前样本模糊隶属度加权读出图上下文 [B, D]
        pooled_context = torch.bmm(membership.unsqueeze(1), updated_nodes).squeeze(1)
        refined = z_norm + self.res_scale * self.readout_proj(pooled_context)
        return self.out_norm(refined)


class SoftFuzzyContrastiveLoss(nn.Module):
    """
    软目标多模态模糊对比损失 + 类别监督正样本对齐
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temp = temperature

    def forward(
        self,
        z_img: torch.Tensor,
        z_txt: torch.Tensor,
        mu_img: torch.Tensor,
        mu_txt: torch.Tensor,
        labels: torch.Tensor = None
    ) -> torch.Tensor:
        z_img_n = F.normalize(z_img, p=2, dim=-1)
        z_txt_n = F.normalize(z_txt, p=2, dim=-1)

        target_sim = torch.matmul(mu_img, mu_txt.T)
        if labels is not None:
            class_mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float()
            target_sim = 0.5 * target_sim + 0.5 * class_mask

        soft_targets = target_sim / (target_sim.sum(dim=-1, keepdim=True) + 1e-7)

        logits_i2t = torch.matmul(z_img_n, z_txt_n.T) / self.temp
        logits_t2i = torch.matmul(z_txt_n, z_img_n.T) / self.temp

        loss_i2t = -torch.sum(soft_targets * F.log_softmax(logits_i2t, dim=-1), dim=-1).mean()
        loss_t2i = -torch.sum(soft_targets.T * F.log_softmax(logits_t2i, dim=-1), dim=-1).mean()
        return 0.5 * (loss_i2t + loss_t2i)


class FPG_GCL_Network(nn.Module):
    """
    模糊原型引导的图对比学习网络（统一训练与纯视觉推理接口）
    """
    def __init__(
        self,
        visual_in_dim: int = 512,
        text_in_dim: int = 512,
        proj_dim: int = 256,
        num_classes: int = 15,
        num_prototypes: int = 30,
        dropout_rate: float = 0.3
    ):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(visual_in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, proj_dim)
        )
        self.txt_proj = nn.Sequential(
            nn.Linear(text_in_dim, proj_dim),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, proj_dim)
        )

        self.fuzzy_layer = FuzzyPrototypeLayer(feat_dim=proj_dim, num_prototypes=num_prototypes)
        self.graph_reasoning = FuzzyPrototypeGraphReasoning(feat_dim=proj_dim, num_prototypes=num_prototypes)
        self.criterion_contrastive = SoftFuzzyContrastiveLoss(temperature=0.07)

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(proj_dim, num_classes)
        )

    def encode_image(self, img_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_i = self.img_proj(img_feat)
        z_i_norm, mu_i, log_mu_i = self.fuzzy_layer(z_i)
        z_i_graph = self.graph_reasoning(z_i_norm, self.fuzzy_layer.prototypes, mu_i, log_mu_i)
        return z_i_graph, mu_i

    def encode_text(self, txt_feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_t = self.txt_proj(txt_feat)
        z_t_norm, mu_t, log_mu_t = self.fuzzy_layer(z_t)
        z_t_graph = self.graph_reasoning(z_t_norm, self.fuzzy_layer.prototypes, mu_t, log_mu_t)
        return z_t_graph, mu_t

    def forward(
        self,
        img_feat: torch.Tensor,
        txt_feat: torch.Tensor = None,
        labels: torch.Tensor = None
    ):
        z_i_graph, mu_i = self.encode_image(img_feat)
        logits = self.classifier(z_i_graph)

        if txt_feat is not None and labels is not None:
            z_t_graph, mu_t = self.encode_text(txt_feat)
            cls_loss = F.cross_entropy(logits, labels)
            contrastive_loss = self.criterion_contrastive(z_i_graph, z_t_graph, mu_i, mu_t, labels=labels)
            return logits, cls_loss, contrastive_loss

        return logits, z_i_graph