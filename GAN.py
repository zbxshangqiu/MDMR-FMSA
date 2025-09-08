import torch
import torch.nn as nn
import torch.nn.functional as F


# ========== Generator ==========
class Generator(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, h_a, h_t):
        # concat two modality features
        x = torch.cat([h_a, h_t], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = torch.tanh(self.fc3(x))  # predicted feature for missing modality
        return x


# ========== Discriminator ==========
class Discriminator(nn.Module):
    def __init__(self, in_dim, hidden_dim):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 1)

    def forward(self, h_v, h_hat):
        """
        h_v: true feature of missing modality
        h_hat: generated feature
        Both fed into D for adversarial learning
        """
        # stack true and fake separately
        x_real = F.relu(self.fc1(h_v))
        x_real = F.relu(self.fc2(x_real))
        out_real = torch.sigmoid(self.fc3(x_real))

        x_fake = F.relu(self.fc1(h_hat.detach()))
        x_fake = F.relu(self.fc2(x_fake))
        out_fake = torch.sigmoid(self.fc3(x_fake))

        return out_real, out_fake


# ========== Example Usage ==========
if __name__ == "__main__":
    batch_size, feat_dim = 16, 128

    # assume each modality feature is 128-d
    h_a = torch.randn(batch_size, feat_dim)  # audio feature
    h_t = torch.randn(batch_size, feat_dim)  # text feature
    h_v = torch.randn(batch_size, feat_dim)  # vision feature (ground-truth)

    # initialize models
    G = Generator(in_dim=feat_dim*2, hidden_dim=256, out_dim=feat_dim)
    D = Discriminator(in_dim=feat_dim, hidden_dim=256)

    # generate fake visual feature
    h_v_hat = G(h_a, h_t)

    # discriminator judge
    out_real, out_fake = D(h_v, h_v_hat)

    print("Generated feature shape:", h_v_hat.shape)
    print("Discriminator outputs -> real:", out_real.mean().item(),
          " fake:", out_fake.mean().item())
