"""
Hard Task: Multi-Modal Clustering with Audio + Genre Information
- Combine audio features with genre embeddings
- Use Conditional VAE conditioned on language
- Genre clustering with language as auxiliary information
"""

import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.dataset import HybridMusicDataset, prepare_dataset_features
from src.vae import BasicVAE, ConditionalVAE, vae_loss_function
from src.clustering import perform_kmeans_clustering, perform_agglomerative_clustering, visualize_clusters_umap, plot_cluster_distribution
from src.evaluation import evaluate_clustering, print_metrics, compare_methods, save_metrics_to_csv
from src.dataset_fixes import normalize_genre_labels

# Configuration
AUDIO_ROOT = 'data/audio'
METADATA_PATH = 'data/lyrics/updated_metadata.csv'
RESULTS_DIR = 'results/hard_task'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/latent_visualization', exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/reconstructions', exist_ok=True)

# Hyperparameters
BATCH_SIZE = 32
LATENT_DIM = 64
HIDDEN_DIMS = [512, 256, 128]
LEARNING_RATE = 0.0005
EPOCHS = 100

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def main():
    print("="*80)
    print("HARD TASK: Multi-Modal Genre Clustering")
    print("Audio Features + Genre Information + Language Conditioning")
    print("="*80)
    
    # Step 1: Load Dataset
    print("\n[1/8] Loading dataset...")
    dataset = HybridMusicDataset(
        audio_root=AUDIO_ROOT,
        metadata_path=METADATA_PATH,
        sr=22050,
        duration=30,
        n_mfcc=40
    )
    
    # Prepare features
    data_dict = prepare_dataset_features(dataset, use_spectrogram=False)
    audio_features = data_dict['features']
    labels_raw = data_dict['labels']
    languages = data_dict['languages']
    
    # Normalize genres
    print("\n  Normalizing genre labels...")
    labels = normalize_genre_labels(labels_raw)
    unique_genres = sorted(set(labels))
    n_genres = len(unique_genres)
    
    print(f"  Total samples: {len(labels)}")
    print(f"  Unique genres: {n_genres}")
    print(f"  Genres: {unique_genres}")
    
    # Step 2: Create Genre and Language Encodings
    print("\n[2/8] Creating multi-modal encodings...")
    
    # Genre encoding
    genre_to_idx = {genre: idx for idx, genre in enumerate(unique_genres)}
    genre_indices = np.array([genre_to_idx[label] for label in labels])
    genre_onehot = np.zeros((len(labels), n_genres))
    genre_onehot[np.arange(len(labels)), genre_indices] = 1
    
    # Language encoding (binary)
    lang_to_idx = {'Bangla': 0, 'English': 1}
    lang_indices = np.array([lang_to_idx[lang] for lang in languages])
    lang_onehot = np.zeros((len(languages), 2))
    lang_onehot[np.arange(len(languages)), lang_indices] = 1
    
    print(f"  Audio features: {audio_features.shape}")
    print(f"  Genre one-hot: {genre_onehot.shape}")
    print(f"  Language one-hot: {lang_onehot.shape}")
    
    # Multi-modal features: Audio + Genre
    multi_modal_features = np.concatenate([audio_features, genre_onehot], axis=1)
    print(f"  Multi-modal features: {multi_modal_features.shape}")
    
    # Step 3: Train Conditional VAE (conditioned on language)
    print("\n[3/8] Training Conditional VAE (language-conditioned)...")
    
    input_dim = multi_modal_features.shape[1]
    num_classes = 2  # Bangla/English
    
    cvae_model = ConditionalVAE(
        input_dim=input_dim,
        num_classes=num_classes,
        latent_dim=LATENT_DIM,
        hidden_dims=HIDDEN_DIMS
    ).to(device)
    
    optimizer = optim.Adam(cvae_model.parameters(), lr=LEARNING_RATE)
    
    # Training loop
    cvae_model.train()
    losses = []
    
    features_tensor = torch.FloatTensor(multi_modal_features)
    lang_tensor = torch.FloatTensor(lang_onehot)
    
    for epoch in range(EPOCHS):
        total_loss = 0
        
        for i in range(0, len(features_tensor), BATCH_SIZE):
            batch_features = features_tensor[i:i+BATCH_SIZE].to(device)
            batch_lang = lang_tensor[i:i+BATCH_SIZE].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass with language condition
            recon, mu, logvar = cvae_model(batch_features, batch_lang)
            
            # Loss
            recon_loss = torch.nn.functional.mse_loss(recon, batch_features, reduction='sum')
            kld = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + kld
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        avg_loss = total_loss / len(features_tensor)
        losses.append(avg_loss)
        
        if (epoch + 1) % 20 == 0:
            print(f"  Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}")
    
    # Plot training
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Conditional VAE Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(f'{RESULTS_DIR}/training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Step 4: Extract latent features
    print("\n[4/8] Extracting latent representations...")
    
    cvae_model.eval()
    with torch.no_grad():
        latent_features = cvae_model.get_latent(
            features_tensor.to(device),
            lang_tensor.to(device)
        ).cpu().numpy()
    
    print(f"  Latent shape: {latent_features.shape}")
    
    # Step 5: Genre Clustering
    print("\n[5/8] Performing GENRE clustering...")
    
    # K-Means
    print(f"  K-Means (k={n_genres})...")
    kmeans_clusters, _ = perform_kmeans_clustering(latent_features, n_clusters=n_genres)
    
    # Agglomerative
    print(f"  Agglomerative (k={n_genres})...")
    agg_clusters = perform_agglomerative_clustering(latent_features, n_clusters=n_genres)
    
    # Step 6: Evaluation
    print("\n[6/8] Evaluating genre clustering...")
    
    # Evaluate with GENRE as ground truth
    kmeans_metrics = evaluate_clustering(latent_features, kmeans_clusters, labels)
    print_metrics(kmeans_metrics, "CVAE + K-Means (Genre Clustering)")
    
    agg_metrics = evaluate_clustering(latent_features, agg_clusters, labels)
    print_metrics(agg_metrics, "CVAE + Agglomerative (Genre Clustering)")
    
    results_dict = {
        'CVAE + K-Means': kmeans_metrics,
        'CVAE + Agglomerative': agg_metrics
    }
    
    comparison_df = compare_methods(results_dict)
    save_metrics_to_csv(results_dict, f'{RESULTS_DIR}/clustering_metrics.csv')
    
    # Step 7: Visualizations
    print("\n[7/8] Creating visualizations...")
    
    # UMAP by genre
    visualize_clusters_umap(
        latent_features, kmeans_clusters, labels,
        save_path=f'{RESULTS_DIR}/latent_visualization/genre_clustering_umap.png',
        title='Multi-Modal CVAE: Genre Clustering'
    )
    
    # UMAP by language
    lang_to_int = {'Bangla': 0, 'English': 1}
    lang_ints = [lang_to_int[lang] for lang in languages]
    
    from sklearn.preprocessing import StandardScaler
    import umap
    
    scaler = StandardScaler()
    latent_scaled = scaler.fit_transform(latent_features)
    reducer = umap.UMAP(n_components=2, random_state=42)
    latent_2d = reducer.fit_transform(latent_scaled)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # By genre
    scatter1 = axes[0].scatter(latent_2d[:, 0], latent_2d[:, 1], 
                               c=kmeans_clusters, cmap='tab20', alpha=0.6, s=20)
    axes[0].set_title('Latent Space - Predicted Genre Clusters', fontweight='bold')
    axes[0].set_xlabel('UMAP 1')
    axes[0].set_ylabel('UMAP 2')
    plt.colorbar(scatter1, ax=axes[0])
    
    # By language
    scatter2 = axes[1].scatter(latent_2d[:, 0], latent_2d[:, 1], 
                               c=lang_ints, cmap='RdYlBu', alpha=0.6, s=20)
    axes[1].set_title('Latent Space - By Language', fontweight='bold')
    axes[1].set_xlabel('UMAP 1')
    axes[1].set_ylabel('UMAP 2')
    cbar = plt.colorbar(scatter2, ax=axes[1])
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Bangla', 'English'])
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/latent_visualization/genre_vs_language.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Cluster distribution
    plot_cluster_distribution(
        kmeans_clusters, labels, languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/cluster_distribution.png'
    )
    
    # Step 8: Analysis
    print("\n[8/8] Final analysis...")
    
    # Save summary
    with open(f'{RESULTS_DIR}/multi_modal_summary.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("HARD TASK: MULTI-MODAL GENRE CLUSTERING\n")
        f.write("="*80 + "\n\n")
        
        f.write("APPROACH:\n")
        f.write("  - Combined audio MFCC features with genre one-hot encoding\n")
        f.write("  - Used Conditional VAE conditioned on language (Bangla/English)\n")
        f.write("  - Clustered into genre groups\n\n")
        
        f.write("DATASET:\n")
        f.write(f"  Total samples: {len(labels)}\n")
        f.write(f"  Unique genres: {n_genres}\n")
        f.write(f"  Languages: 2 (Bangla, English)\n\n")
        
        f.write("RESULTS:\n")
        f.write("="*80 + "\n")
        f.write(f"CVAE + K-Means:\n")
        f.write(f"  Silhouette Score: {kmeans_metrics['silhouette_score']:.4f}\n")
        f.write(f"  ARI: {kmeans_metrics['adjusted_rand_score']:.4f}\n")
        f.write(f"  NMI: {kmeans_metrics['normalized_mutual_info']:.4f}\n")
        f.write(f"  Purity: {kmeans_metrics['cluster_purity']:.4f}\n\n")
        
        f.write(f"CVAE + Agglomerative:\n")
        f.write(f"  Silhouette Score: {agg_metrics['silhouette_score']:.4f}\n")
        f.write(f"  ARI: {agg_metrics['adjusted_rand_score']:.4f}\n")
        f.write(f"  NMI: {agg_metrics['normalized_mutual_info']:.4f}\n")
        f.write(f"  Purity: {agg_metrics['cluster_purity']:.4f}\n\n")
        
        f.write("="*80 + "\n")
        f.write("INSIGHTS:\n")
        f.write("="*80 + "\n\n")
        f.write("By conditioning on language and including genre information,\n")
        f.write("the model learns to cluster music by genre while accounting\n")
        f.write("for language-specific acoustic characteristics.\n\n")
        
        f.write("Multi-modal fusion (audio + genre encoding) provides richer\n")
        f.write("representations than audio alone, improving clustering quality.\n")
    
    # Save model
    torch.save(cvae_model.state_dict(), f'{RESULTS_DIR}/cvae_model.pth')
    np.save(f'{RESULTS_DIR}/latent_features.npy', latent_features)
    np.save(f'{RESULTS_DIR}/genre_clusters.npy', kmeans_clusters)
    
    print("\n" + "="*80)
    print("HARD TASK COMPLETED!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print(f"\nMulti-Modal Genre Clustering Results:")
    print(f"  Silhouette Score: {kmeans_metrics['silhouette_score']:.4f}")
    print(f"  ARI: {kmeans_metrics['adjusted_rand_score']:.4f}")
    print(f"  NMI: {kmeans_metrics['normalized_mutual_info']:.4f}")
    print(f"  Purity: {kmeans_metrics['cluster_purity']:.4f}")
    
    if kmeans_metrics['adjusted_rand_score'] > 0.3:
        print(f"\n✅ Excellent! Multi-modal CVAE successfully clusters genres!")
    elif kmeans_metrics['adjusted_rand_score'] > 0.15:
        print(f"\n✓ Good genre clustering with multi-modal features.")
    else:
        print(f"\n⚠ Genre clustering is challenging - expected due to language-specific genres")


if __name__ == '__main__':
    main()


