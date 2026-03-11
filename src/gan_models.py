import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm


class Generator(nn.Module):

    def __init__(self, latent_dim=128, num_classes=5):

        super().__init__()

        self.label_emb = nn.Embedding(num_classes, latent_dim)

        self.net = nn.Sequential(

            nn.ConvTranspose2d(latent_dim*2, 1024, 4, 1, 0),
            nn.BatchNorm2d(1024),
            nn.ReLU(True),

            nn.ConvTranspose2d(1024, 512, 4, 2, 1),
            nn.BatchNorm2d(512),
            nn.ReLU(True),

            nn.ConvTranspose2d(512, 256, 4, 2, 1),
            nn.BatchNorm2d(256),
            nn.ReLU(True),

            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.ReLU(True),

            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.ReLU(True),

            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.BatchNorm2d(32),
            nn.ReLU(True),

            nn.ConvTranspose2d(32, 1, 4, 2, 1),
            nn.Tanh()
        )

    def forward(self, z, labels):

        label_embedding = self.label_emb(labels)
        label_embedding = label_embedding.unsqueeze(2).unsqueeze(3)
        x = torch.cat([z, label_embedding], dim=1)
        return self.net(x)

class Discriminator(nn.Module):

    def __init__(self, num_classes=5):

        super().__init__()

        self.net = nn.Sequential(

            spectral_norm(nn.Conv2d(1, 64, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(64, 128, 4, 2, 1)),
            nn.InstanceNorm2d(128, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(128, 256, 4, 2, 1)),
            nn.InstanceNorm2d(256, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(256, 512, 4, 2, 1)),
            nn.InstanceNorm2d(512, affine=True),
            nn.LeakyReLU(0.2, inplace=True),

            spectral_norm(nn.Conv2d(512, 1024, 4, 2, 1)),
            nn.InstanceNorm2d(1024, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.fc = spectral_norm(nn.Linear(1024 * 8 * 8, 1))

        # label embedding
        self.embed = nn.Embedding(num_classes, 1024 * 8 * 8)

    def forward(self, x, labels):

        features = self.net(x)

        features = features.view(features.size(0), -1)

        out = self.fc(features).squeeze()

        # projection term
        projection = torch.sum(
            self.embed(labels) * features,
            dim=1
        )

        return out + projection