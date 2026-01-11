import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class BasicVAE(nn.Module):
    """Basic VAE for MFCC features (Easy Task)"""
    
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128]):
        super(BasicVAE, self).__init__()
        
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        """Encode input to latent distribution parameters"""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent representation"""
        return self.decoder(z)
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def get_latent(self, x):
        """Get latent representation (mean of distribution)"""
        with torch.no_grad():
            mu, _ = self.encode(x)
        return mu


class ConvVAE(nn.Module):
    """Convolutional VAE for spectrograms (Medium Task)"""
    
    def __init__(self, input_channels=1, latent_dim=64):
        super(ConvVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.input_channels = input_channels
        
        # Encoder
        self.encoder = nn.Sequential(
            # Input: (1, 128, T)
            nn.Conv2d(input_channels, 32, kernel_size=4, stride=2, padding=1),  # (32, 64, T/2)
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # (64, 32, T/4)
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),  # (128, 16, T/8)
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1),  # (256, 8, T/16)
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        
        # Calculate flattened size (will be set dynamically)
        self.flatten_size = None
        self.input_shape = None
        
        # Latent space (will be initialized after first forward pass)
        self.fc_mu = None
        self.fc_logvar = None
        self.fc_decode = None
        
        # Decoder
        self.decoder_conv = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            
            nn.ConvTranspose2d(32, input_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid()
        )
        
        self.decoder_input_shape = None
    
    def _init_latent_layers(self, flatten_size):
        """Initialize latent layers based on encoder output size"""
        self.flatten_size = flatten_size
        self.fc_mu = nn.Linear(flatten_size, self.latent_dim).to(next(self.parameters()).device)
        self.fc_logvar = nn.Linear(flatten_size, self.latent_dim).to(next(self.parameters()).device)
        self.fc_decode = nn.Linear(self.latent_dim, flatten_size).to(next(self.parameters()).device)
    
    def encode(self, x):
        # Store input shape for reconstruction
        if self.input_shape is None:
            self.input_shape = x.shape[2:]  # (H, W)
        
        h = self.encoder(x)
        
        # Initialize latent layers on first pass
        if self.fc_mu is None:
            self.decoder_input_shape = h.shape[1:]
            flatten_size = h.view(h.size(0), -1).size(1)
            self._init_latent_layers(flatten_size)
        
        h_flat = h.view(h.size(0), -1)
        mu = self.fc_mu(h_flat)
        logvar = self.fc_logvar(h_flat)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        h = self.fc_decode(z)
        h = h.view(h.size(0), *self.decoder_input_shape)
        recon = self.decoder_conv(h)
        
        # Resize to match input if needed
        if recon.shape[2:] != self.input_shape:
            recon = torch.nn.functional.interpolate(
                recon, size=self.input_shape, mode='bilinear', align_corners=False
            )
        
        return recon
    
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def get_latent(self, x):
        with torch.no_grad():
            mu, _ = self.encode(x)
        return mu


class BetaVAE(BasicVAE):
    """Beta-VAE for disentangled representations (Hard Task)"""
    
    def __init__(self, input_dim, latent_dim=32, hidden_dims=[256, 128], beta=4.0):
        super(BetaVAE, self).__init__(input_dim, latent_dim, hidden_dims)
        self.beta = beta
    
    def loss_function(self, recon_x, x, mu, logvar):
        """Beta-VAE loss with adjustable beta"""
        recon_loss = F.mse_loss(recon_x, x, reduction='sum')
        kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        return recon_loss + self.beta * kld, recon_loss, kld


class ConditionalVAE(nn.Module):
    """Conditional VAE with label conditioning (Hard Task)"""
    
    def __init__(self, input_dim, num_classes, latent_dim=32, hidden_dims=[256, 128]):
        super(ConditionalVAE, self).__init__()
        
        self.latent_dim = latent_dim
        self.num_classes = num_classes
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim + num_classes  # Concatenate features with one-hot labels
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Latent space
        self.fc_mu = nn.Linear(hidden_dims[-1], latent_dim)
        self.fc_logvar = nn.Linear(hidden_dims[-1], latent_dim)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim + num_classes
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = hidden_dim
        
        decoder_layers.append(nn.Linear(hidden_dims[0], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x, labels):
        """Encode with condition"""
        x_cond = torch.cat([x, labels], dim=1)
        h = self.encoder(x_cond)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z, labels):
        """Decode with condition"""
        z_cond = torch.cat([z, labels], dim=1)
        return self.decoder(z_cond)
    
    def forward(self, x, labels):
        mu, logvar = self.encode(x, labels)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, labels)
        return recon, mu, logvar
    
    def get_latent(self, x, labels):
        with torch.no_grad():
            mu, _ = self.encode(x, labels)
        return mu


def vae_loss_function(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE loss = Reconstruction loss + KL divergence
    
    Args:
        recon_x: Reconstructed input
        x: Original input
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        beta: Weight for KL divergence (beta-VAE)
    """
    # Reconstruction loss (MSE)
    recon_loss = F.mse_loss(recon_x, x, reduction='sum')
    
    # KL divergence
    # KLD = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    
    return recon_loss + beta * kld, recon_loss, kld


def train_vae(model, dataloader, optimizer, device, epochs=50, beta=1.0):
    """Train VAE model"""
    model.train()
    losses = []
    
    for epoch in range(epochs):
        total_loss = 0
        total_recon = 0
        total_kld = 0
        
        for batch in dataloader:
            if isinstance(batch, dict):
                # Handle different data formats
                if 'mfcc' in batch:
                    x = batch['mfcc'].to(device)
                elif 'spectrogram' in batch:
                    x = batch['spectrogram'].to(device)
                else:
                    continue
            else:
                x = batch.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            recon, mu, logvar = model(x)
            
            # Compute loss
            loss, recon_loss, kld = vae_loss_function(recon, x, mu, logvar, beta)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kld += kld.item()
        
        avg_loss = total_loss / len(dataloader.dataset)
        avg_recon = total_recon / len(dataloader.dataset)
        avg_kld = total_kld / len(dataloader.dataset)
        
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}, "
                  f"Recon: {avg_recon:.4f}, KLD: {avg_kld:.4f}")
    
    return losses


def extract_latent_representations(model, dataloader, device):
    """Extract latent representations from trained VAE"""
    model.eval()
    latent_vectors = []
    
    with torch.no_grad():
        for batch in dataloader:
            if isinstance(batch, dict):
                if 'mfcc' in batch:
                    x = batch['mfcc'].to(device)
                elif 'spectrogram' in batch:
                    x = batch['spectrogram'].to(device)
                else:
                    continue
            else:
                x = batch.to(device)
            
            mu, _ = model.encode(x)
            latent_vectors.append(mu.cpu().numpy())
    
    return np.vstack(latent_vectors)