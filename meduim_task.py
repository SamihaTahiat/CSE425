"""
Medium Task: Enhanced VAE with Convolutional Architecture
- Enhance VAE with convolutional architecture for spectrograms
- Experiment with multiple clustering algorithms
- Comprehensive evaluation and analysis
"""

import os
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

from src.dataset import SpectrogramDataset
from src.vae import ConvVAE, train_vae, extract_latent_representations, vae_loss_function
from src.clustering import (
    perform_kmeans_clustering,
    perform_agglomerative_clustering,
    perform_dbscan_clustering,
    visualize_clusters_tsne,
    visualize_clusters_umap,
    plot_cluster_distribution
)
from src.evaluation import (
    evaluate_clustering,
    print_metrics,
    compare_methods,
    save_metrics_to_csv
)
from src.language_analysis import (
    evaluate_language_separation,
    visualize_language_separation,
    compare_language_separation_across_methods
)

# Configuration
AUDIO_ROOT = 'data/audio'
RESULTS_DIR = 'results/medium_task'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/latent_visualization', exist_ok=True)

# Hyperparameters
BATCH_SIZE = 16
LATENT_DIM = 64
LEARNING_RATE = 0.0005
EPOCHS = 60
N_CLUSTERS = 2  # Binary: Bangla vs English

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def main():
    print("="*80)
    print("MEDIUM TASK: Convolutional VAE for Language Classification")
    print("Using Mel-Spectrograms for Binary Clustering (Bangla vs English)")
    print("="*80)
    
    # Step 1: Load Dataset with Spectrograms
    print("\n[1/7] Loading dataset and extracting spectrograms...")
    dataset = SpectrogramDataset(
        audio_root=AUDIO_ROOT,
        sr=22050,
        duration=10,  # Shorter duration for faster processing
        n_mels=128,
        n_fft=2048,
        hop_length=512
    )
    
    print(f"Total samples: {len(dataset)}")
    
    # Collect labels - IGNORE GENRE, focus on LANGUAGE
    labels = [dataset[i]['label'] for i in range(len(dataset))]  # Genres (not used)
    languages = [dataset[i]['language'] for i in range(len(dataset))]  # TARGET
    
    print(f"Target: Language classification (Bangla vs English)")
    
    # Language distribution
    from collections import Counter
    lang_counts = Counter(languages)
    print(f"\nLanguage distribution:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} samples ({count/len(languages)*100:.1f}%)")
    
    # Step 2: Create DataLoader
    print("\n[2/7] Creating DataLoader...")
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    
    # Get sample to determine input shape
    sample = dataset[0]
    input_shape = sample['spectrogram'].shape
    print(f"Spectrogram shape: {input_shape}")
    
    # Step 3: Train Convolutional VAE
    print("\n[3/7] Training Convolutional VAE...")
    conv_vae = ConvVAE(
        input_channels=1,
        latent_dim=LATENT_DIM
    ).to(device)
    
    optimizer = optim.Adam(conv_vae.parameters(), lr=LEARNING_RATE)
    
    # Custom training loop for spectrogram data
    losses = []
    conv_vae.train()
    
    for epoch in range(EPOCHS):
        total_loss = 0
        total_recon = 0
        total_kld = 0
        
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            x = batch['spectrogram'].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            recon, mu, logvar = conv_vae(x)
            
            # Compute loss
            loss, recon_loss, kld = vae_loss_function(recon, x, mu, logvar, beta=1.0)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            total_recon += recon_loss.item()
            total_kld += kld.item()
        
        avg_loss = total_loss / len(dataset)
        avg_recon = total_recon / len(dataset)
        avg_kld = total_kld / len(dataset)
        
        losses.append(avg_loss)
        
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.4f}, "
                  f"Recon: {avg_recon:.4f}, KLD: {avg_kld:.4f}")
    
    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('Convolutional VAE Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(f'{RESULTS_DIR}/training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Step 4: Extract latent representations
    print("\n[4/7] Extracting latent representations...")
    conv_vae.eval()
    latent_vectors = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting latents"):
            x = batch['spectrogram'].to(device)
            mu, _ = conv_vae.encode(x)
            latent_vectors.append(mu.cpu().numpy())
    
    latent_features = np.vstack(latent_vectors)
    print(f"Latent features shape: {latent_features.shape}")
    
    # Step 5: Multiple Clustering Algorithms for LANGUAGE
    print("\n[5/7] Performing binary clustering with multiple algorithms...")
    
    # K-Means (k=2)
    print("\n  K-Means clustering (k=2)...")
    kmeans_clusters, _ = perform_kmeans_clustering(latent_features, n_clusters=N_CLUSTERS)
    
    # Agglomerative Clustering (Ward linkage, k=2)
    print("  Agglomerative clustering (Ward, k=2)...")
    agg_ward_clusters = perform_agglomerative_clustering(latent_features, n_clusters=N_CLUSTERS, linkage='ward')
    
    # Agglomerative Clustering (Average linkage, k=2)
    print("  Agglomerative clustering (Average, k=2)...")
    agg_avg_clusters = perform_agglomerative_clustering(latent_features, n_clusters=N_CLUSTERS, linkage='average')
    
    # DBSCAN (experimental - may find more than 2 clusters)
    print("  DBSCAN clustering...")
    dbscan_clusters = perform_dbscan_clustering(latent_features, eps=2.0, min_samples=5)
    n_dbscan_clusters = len(set(dbscan_clusters)) - (1 if -1 in dbscan_clusters else 0)
    print(f"    DBSCAN found {n_dbscan_clusters} clusters (excluding noise)")
    
    # Step 6: Comprehensive Evaluation using LANGUAGE as ground truth
    print("\n[6/7] Evaluating language clustering results...")
    
    results_dict = {}
    
    # Evaluate K-Means
    kmeans_metrics = evaluate_clustering(latent_features, kmeans_clusters, languages)
    print_metrics(kmeans_metrics, "ConvVAE + K-Means (Language)")
    results_dict['ConvVAE + K-Means'] = kmeans_metrics
    
    # Evaluate Agglomerative (Ward)
    agg_ward_metrics = evaluate_clustering(latent_features, agg_ward_clusters, languages)
    print_metrics(agg_ward_metrics, "ConvVAE + Agglomerative (Ward)")
    results_dict['ConvVAE + Agglomerative (Ward)'] = agg_ward_metrics
    
    # Evaluate Agglomerative (Average)
    agg_avg_metrics = evaluate_clustering(latent_features, agg_avg_clusters, languages)
    print_metrics(agg_avg_metrics, "ConvVAE + Agglomerative (Average)")
    results_dict['ConvVAE + Agglomerative (Average)'] = agg_avg_metrics
    
    # Evaluate DBSCAN (if clusters found)
    if n_dbscan_clusters > 1:
        dbscan_metrics = evaluate_clustering(latent_features, dbscan_clusters, languages)
        print_metrics(dbscan_metrics, "ConvVAE + DBSCAN")
        results_dict['ConvVAE + DBSCAN'] = dbscan_metrics
    
    # Compare methods
    comparison_df = compare_methods(results_dict)
    
    # Save metrics
    save_metrics_to_csv(results_dict, f'{RESULTS_DIR}/clustering_metrics.csv')
    
    # Step 7: Visualizations
    print("\n[7/8] Creating visualizations...")
    
    # t-SNE for K-Means (colored by language)
    print("\nGenerating t-SNE visualization...")
    visualize_clusters_tsne(
        latent_features,
        kmeans_clusters,
        languages,  # Color by actual language
        save_path=f'{RESULTS_DIR}/latent_visualization/convvae_kmeans_tsne.png',
        title='ConvVAE + K-Means - Language Clustering (t-SNE)'
    )
    
    # UMAP for K-Means
    print("\nGenerating UMAP visualization...")
    visualize_clusters_umap(
        latent_features,
        kmeans_clusters,
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/convvae_kmeans_umap.png',
        title='ConvVAE + K-Means - Language Clustering (UMAP)'
    )
    
    # Cluster distribution by language
    print("\nGenerating cluster distribution plots...")
    plot_cluster_distribution(
        kmeans_clusters,
        languages,  # Show language as the main label
        languages,  # Same for both
        save_path=f'{RESULTS_DIR}/latent_visualization/cluster_distribution.png'
    )
    
    # Visualization comparison for different clustering methods
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(latent_features)
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features_scaled)
    
    # K-Means
    axes[0, 0].scatter(features_2d[:, 0], features_2d[:, 1], c=kmeans_clusters, cmap='tab10', alpha=0.6, s=20)
    axes[0, 0].set_title('K-Means')
    axes[0, 0].set_xlabel('t-SNE 1')
    axes[0, 0].set_ylabel('t-SNE 2')
    
    # Agglomerative Ward
    axes[0, 1].scatter(features_2d[:, 0], features_2d[:, 1], c=agg_ward_clusters, cmap='tab10', alpha=0.6, s=20)
    axes[0, 1].set_title('Agglomerative (Ward)')
    axes[0, 1].set_xlabel('t-SNE 1')
    axes[0, 1].set_ylabel('t-SNE 2')
    
    # Agglomerative Average
    axes[1, 0].scatter(features_2d[:, 0], features_2d[:, 1], c=agg_avg_clusters, cmap='tab10', alpha=0.6, s=20)
    axes[1, 0].set_title('Agglomerative (Average)')
    axes[1, 0].set_xlabel('t-SNE 1')
    axes[1, 0].set_ylabel('t-SNE 2')
    
    # DBSCAN
    axes[1, 1].scatter(features_2d[:, 0], features_2d[:, 1], c=dbscan_clusters, cmap='tab10', alpha=0.6, s=20)
    axes[1, 1].set_title('DBSCAN')
    axes[1, 1].set_xlabel('t-SNE 1')
    axes[1, 1].set_ylabel('t-SNE 2')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/latent_visualization/clustering_comparison.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Step 8: Language Separation Analysis
    print("\n[8/8] Analyzing English-Bangla Language Separation...")
    
    # Analyze language separation for ConvVAE
    convvae_lang_results = evaluate_language_separation(
        latent_features,
        languages,
        method_name="ConvVAE"
    )
    
    # Visualize language separation
    visualize_language_separation(
        latent_features,
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/language_separation_convvae.png',
        title='ConvVAE: English vs Bangla Separation'
    )
    
    # Save language results
    lang_results_df = compare_language_separation_across_methods(
        {'ConvVAE': convvae_lang_results},
        save_path=f'{RESULTS_DIR}/latent_visualization/language_separation_comparison.png'
    )
    lang_results_df.to_csv(f'{RESULTS_DIR}/language_separation_metrics.csv', index=False)
    
    # Save model and features
    torch.save(conv_vae.state_dict(), f'{RESULTS_DIR}/convvae_model.pth')
    np.save(f'{RESULTS_DIR}/latent_features.npy', latent_features)
    np.save(f'{RESULTS_DIR}/kmeans_clusters.npy', kmeans_clusters)
    
    print("\n" + "="*80)
    print("MEDIUM TASK COMPLETED!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("\nBest method for LANGUAGE clustering:")
    for metric_name in ['silhouette_score', 'adjusted_rand_score', 'cluster_purity']:
        best_method = max(results_dict.items(), key=lambda x: x[1].get(metric_name, -float('inf')))
        if metric_name in best_method[1]:
            print(f"  Best {metric_name}: {best_method[0]} ({best_method[1][metric_name]:.4f})")
    
    print(f"\nLanguage Classification Performance:")
    print(f"  SVM Accuracy: {convvae_lang_results['svm_accuracy']:.4f}")
    print(f"  Language Purity: {convvae_lang_results['language_purity']:.4f}")
    
    if convvae_lang_results['svm_accuracy'] > 0.85:
        print(f"\n✅ Excellent! ConvVAE learns strong language-discriminative features!")
    elif convvae_lang_results['svm_accuracy'] > 0.70:
        print(f"\n✓ Good language discrimination from spectrograms.")
    else:
        print(f"\n⚠ Consider: more epochs or different spectrogram parameters")


if __name__ == '__main__':
    main()

