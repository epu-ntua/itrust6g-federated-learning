import torch
import torch.nn as nn


class VariationalAutoencoder(nn.Module):
    def __init__(self, input_size, latent_dim=2):
        super(VariationalAutoencoder, self).__init__()
        self.is_vae = True

        self.input_size = input_size
        self.latent_dim = latent_dim

        # Intermediate layer sizes
        size_66 = int(input_size * 0.66)
        size_33 = int(input_size * 0.33)

        # Shared encoder backbone
        self.encoder = nn.Sequential(
            nn.Linear(input_size, size_66),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(size_66, size_33),
            nn.ReLU(),
            nn.Dropout(p=0.2)
        )

        # Latent space parameters
        self.fc_mu = nn.Linear(size_33, latent_dim)
        self.fc_logvar = nn.Linear(size_33, latent_dim)

        # Decoder (mirrored)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, size_33),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(size_33, size_66),
            nn.ReLU(),
            nn.Dropout(p=0.2),
            nn.Linear(size_66, input_size)
        )

    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        z = self.reparameterize(mu, logvar)
        reconstruction = self.decoder(z)

        return reconstruction, mu, logvar


def load_model(input_size, latent_dim=2):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return VariationalAutoencoder(input_size, latent_dim).to(device)
