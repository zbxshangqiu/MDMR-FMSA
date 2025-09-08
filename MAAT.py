import torch
import torch.nn as nn
import torch.nn.functional as F


# ===== 基础 MLP 生成器 =====
class Generator(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))
        return x


# ===== 判别器 =====
class Discriminator(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return torch.sigmoid(self.fc3(x))


# ===== MAAT 模块 =====
class MAAT(nn.Module):
    def __init__(self, feat_dim, hidden_dim=256, lambda_c=10.0):
        super(MAAT, self).__init__()

        # G: non-text -> text
        self.G_v2t = Generator(feat_dim, hidden_dim, feat_dim)
        self.G_a2t = Generator(feat_dim, hidden_dim, feat_dim)

        # G: text -> non-text
        self.G_t2v = Generator(feat_dim, hidden_dim, feat_dim)
        self.G_t2a = Generator(feat_dim, hidden_dim, feat_dim)

        # D: 判别器
        self.D_t = Discriminator(feat_dim, hidden_dim)
        self.D_v = Discriminator(feat_dim, hidden_dim)
        self.D_a = Discriminator(feat_dim, hidden_dim)

        self.lambda_c = lambda_c
        self.l1_loss = nn.L1Loss()
        self.mse_loss = nn.MSELoss()

    def forward(self, h_t, h_v, h_a):
        """
        h_t: text feature
        h_v: visual feature
        h_a: audio feature
        """
        # 分布变换
        h_v2t = self.G_v2t(h_v)  # v -> t
        h_a2t = self.G_a2t(h_a)  # a -> t
        h_t2v = self.G_t2v(h_t)  # t -> v
        h_t2a = self.G_t2a(h_t)  # t -> a

        return h_v2t, h_a2t, h_t2v, h_t2a

    def maat_loss(self, h_t, h_v, h_a):
        """
        计算公式 (5) 的总损失
        """
        # 生成器输出
        h_v2t = self.G_v2t(h_v)
        h_a2t = self.G_a2t(h_a)
        h_t2v = self.G_t2v(h_t)
        h_t2a = self.G_t2a(h_t)

        # === 生成器损失 L_g ===
        loss_g = self.mse_loss(self.D_t(h_v2t), torch.ones_like(self.D_t(h_v2t))) \
               + self.mse_loss(self.D_t(h_a2t), torch.ones_like(self.D_t(h_a2t)))

        # === 判别器损失 L_d ===
        loss_d = self.mse_loss(self.D_t(h_t), torch.ones_like(self.D_t(h_t))) \
               + self.mse_loss(self.D_v(h_v), torch.ones_like(self.D_v(h_v))) \
               + self.mse_loss(self.D_a(h_a), torch.ones_like(self.D_a(h_a)))

        # === 循环一致性损失 L_c ===
        loss_c = self.l1_loss(self.G_v2t(self.G_t2v(h_t)), h_t) \
               + self.l1_loss(self.G_t2v(self.G_v2t(h_v)), h_v) \
               + self.l1_loss(self.G_a2t(self.G_t2a(h_t)), h_t) \
               + self.l1_loss(self.G_t2a(self.G_a2t(h_a)), h_a)

        # 总损失
        loss_total = loss_g + loss_d + self.lambda_c * loss_c

        return loss_total, {"L_g": loss_g.item(), "L_d": loss_d.item(), "L_c": loss_c.item()}


# ========== Example Usage ==========
if __name__ == "__main__":
    batch_size, feat_dim = 16, 128
    h_t = torch.randn(batch_size, feat_dim)  # text features
    h_v = torch.randn(batch_size, feat_dim)  # visual features
    h_a = torch.randn(batch_size, feat_dim)  # audio features

    maat = MAAT(feat_dim)

    # forward
    h_v2t, h_a2t, h_t2v, h_t2a = maat(h_t, h_v, h_a)

    # loss
    loss, detail = maat.maat_loss(h_t, h_v, h_a)

    print("Loss:", loss.item())
    print("Detail:", detail)
