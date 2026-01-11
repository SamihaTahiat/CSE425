"""
Easy Task: Basic VAE for Music Clustering
- Implement basic VAE for feature extraction from music data
- Use hybrid language music dataset (English + Bangla songs)
- Perform clustering using K-Means on latent features
- Visualize clusters using t-SNE or UMAP
- Compare with baseline (PCA + K-Means)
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
from src.vae import BasicVAE, train_vae, extract_latent_representations
from src.clustering import (
    perform_kmeans_clustering, 
    pca_baseline,
    visualize_clusters_tsne,
    visualize_clusters_umap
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
    plot_language_confusion_matrix,
    compare_language_separation_across_methods,
    analyze_per_genre_language_distribution
)

# Configuration
AUDIO_ROOT = 'data/audio'
METADATA_PATH = 'data/lyrics/updated_metadata.csv'
RESULTS_DIR = 'results/easy_task'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/latent_visualization', exist_ok=True)

# Hyperparameters
BATCH_SIZE = 32
LATENT_DIM = 32
HIDDEN_DIMS = [256, 128]
LEARNING_RATE = 0.001
EPOCHS = 50
N_CLUSTERS = 2  # Binary: Bangla vs English

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def main():
    print("="*80)
    print("EASY TASK: Language Classification (Bangla vs English)")
    print("VAE-based Binary Clustering for Language Detection")
    print("="*80)
    
    # Step 1: Load Dataset
    print("\n[1/6] Loading dataset...")
    dataset = HybridMusicDataset(
        audio_root=AUDIO_ROOT,
        metadata_path=METADATA_PATH,
        sr=22050,
        duration=30,
        n_mfcc=40
    )
    
    print(f"Total samples: {len(dataset)}")
    
    # Step 2: Prepare features - IGNORE GENRE, focus on LANGUAGE
    print("\n[2/6] Extracting MFCC features for language clustering...")
    data_dict = prepare_dataset_features(dataset, use_spectrogram=False)
    features = data_dict['features']
    labels = data_dict['labels']  # Genre labels (not used for clustering)
    languages = data_dict['languages']  # MAIN TARGET
    
    print(f"Feature shape: {features.shape}")
    print(f"Target: Language classification (Bangla vs English)")
    
    # Language distribution
    from collections import Counter
    lang_counts = Counter(languages)
    print(f"\nLanguage distribution:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} samples ({count/len(languages)*100:.1f}%)")
    
    # Step 3: Train Basic VAE
    print("\n[3/6] Training Basic VAE for language-discriminative features...")
    input_dim = features.shape[1]
    
    vae_model = BasicVAE(
        input_dim=input_dim,
        latent_dim=LATENT_DIM,
        hidden_dims=HIDDEN_DIMS
    ).to(device)
    
    optimizer = optim.Adam(vae_model.parameters(), lr=LEARNING_RATE)
    
    # Create DataLoader
    features_tensor = torch.FloatTensor(features)
    dataloader = DataLoader(features_tensor, batch_size=BATCH_SIZE, shuffle=True)
    
    # Train
    losses = train_vae(vae_model, dataloader, optimizer, device, epochs=EPOCHS)
    
    # Plot training loss
    plt.figure(figsize=(10, 6))
    plt.plot(losses)
    plt.title('VAE Training Loss - Language Classification')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.savefig(f'{RESULTS_DIR}/training_loss.png', dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved training loss plot to {RESULTS_DIR}/training_loss.png")
    
    # Step 4: Extract latent representations
    print("\n[4/6] Extracting latent representations...")
    latent_features = extract_latent_representations(vae_model, dataloader, device)
    print(f"Latent features shape: {latent_features.shape}")
    
    # Step 5: Clustering for LANGUAGE (not genre)
    print("\n[5/6] Performing binary clustering for language classification...")
    
    # K-Means with k=2 (Bangla vs English)
    print("\nK-Means (k=2) on VAE latent features...")
    vae_clusters, _ = perform_kmeans_clustering(latent_features, n_clusters=N_CLUSTERS)
    
    # Baseline: PCA + K-Means
    print("\nBaseline: PCA + K-Means (k=2)...")
    pca_clusters, pca_features = pca_baseline(features, n_components=50, n_clusters=N_CLUSTERS)
    
    # Step 6: Evaluation using LANGUAGE as ground truth
    print("\n[6/6] Evaluating language clustering results...")
    
    # Evaluate VAE + K-Means
    vae_metrics = evaluate_clustering(latent_features, vae_clusters, languages)
    print_metrics(vae_metrics, "VAE + K-Means (Language)")
    
    # Evaluate PCA + K-Means
    pca_metrics = evaluate_clustering(pca_features, pca_clusters, languages)
    print_metrics(pca_metrics, "PCA + K-Means (Language)")
    
    # Compare methods
    results_dict = {
        'VAE + K-Means': vae_metrics,
        'PCA + K-Means': pca_metrics
    }
    comparison_df = compare_methods(results_dict)
    
    # Save metrics
    save_metrics_to_csv(results_dict, f'{RESULTS_DIR}/clustering_metrics.csv')
    
    # Step 7: Visualizations
    print("\n[7/8] Creating visualizations...")
    
    # t-SNE visualization for VAE (colored by language)
    print("\nGenerating t-SNE visualization for VAE latent space...")
    visualize_clusters_tsne(
        latent_features, 
        vae_clusters, 
        languages,  # Color by actual language
        save_path=f'{RESULTS_DIR}/latent_visualization/vae_tsne.png',
        title='VAE Latent Space - Language Clustering (t-SNE)'
    )
    
    # UMAP visualization for VAE
    print("\nGenerating UMAP visualization for VAE latent space...")
    visualize_clusters_umap(
        latent_features, 
        vae_clusters, 
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/vae_umap.png',
        title='VAE Latent Space - Language Clustering (UMAP)'
    )
    
    # t-SNE visualization for PCA baseline
    print("\nGenerating t-SNE visualization for PCA baseline...")
    visualize_clusters_tsne(
        pca_features, 
        pca_clusters, 
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/pca_tsne.png',
        title='PCA Baseline - Language Clustering (t-SNE)'
    )
    
    # UMAP visualization for PCA baseline
    print("\nGenerating UMAP visualization for PCA baseline...")
    visualize_clusters_umap(
        pca_features, 
        pca_clusters, 
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/pca_umap.png',
        title='PCA Baseline - Language Clustering (UMAP)'
    )
    
    # Step 8: Language Separation Analysis
    print("\n[8/8] Detailed language classification analysis...")
    
    # Analyze VAE language separation
    vae_lang_results = evaluate_language_separation(
        latent_features, 
        languages, 
        method_name="VAE"
    )
    
    # Analyze PCA language separation
    pca_lang_results = evaluate_language_separation(
        pca_features, 
        languages, 
        method_name="PCA"
    )
    
    # Visualize language separation
    print("\nVisualizing language separation in VAE latent space...")
    visualize_language_separation(
        latent_features,
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/language_separation_vae.png',
        title='VAE: English vs Bangla Separation'
    )
    
    print("\nVisualizing language separation in PCA space...")
    visualize_language_separation(
        pca_features,
        languages,
        save_path=f'{RESULTS_DIR}/latent_visualization/language_separation_pca.png',
        title='PCA: English vs Bangla Separation'
    )
    
    # Plot confusion matrices
    plot_language_confusion_matrix(
        vae_lang_results['confusion_matrix'],
        sorted(set(languages)),
        save_path=f'{RESULTS_DIR}/latent_visualization/language_confusion_vae.png'
    )
    
    # Compare language separation across methods
    lang_comparison = compare_language_separation_across_methods(
        {
            'VAE': vae_lang_results,
            'PCA': pca_lang_results
        },
        save_path=f'{RESULTS_DIR}/latent_visualization/language_comparison.png'
    )
    
    # Save language results
    lang_comparison.to_csv(f'{RESULTS_DIR}/language_separation_metrics.csv', index=False)
    
    # Save model
    torch.save(vae_model.state_dict(), f'{RESULTS_DIR}/vae_model.pth')
    print(f"\nSaved VAE model to {RESULTS_DIR}/vae_model.pth")
    
    # Save latent features
    np.save(f'{RESULTS_DIR}/latent_features.npy', latent_features)
    np.save(f'{RESULTS_DIR}/vae_clusters.npy', vae_clusters)
    print(f"Saved latent features and clusters")
    
    print("\n" + "="*80)
    print("EASY TASK COMPLETED!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("\nKey findings - LANGUAGE CLASSIFICATION:")
    print(f"  Clustering Performance (k=2):")
    print(f"    - VAE Silhouette Score: {vae_metrics['silhouette_score']:.4f}")
    print(f"    - PCA Silhouette Score: {pca_metrics['silhouette_score']:.4f}")
    print(f"    - VAE ARI: {vae_metrics['adjusted_rand_score']:.4f}")
    print(f"    - PCA ARI: {pca_metrics['adjusted_rand_score']:.4f}")
    print(f"\n  Supervised Classification:")
    print(f"    - VAE SVM Accuracy: {vae_lang_results['svm_accuracy']:.4f}")
    print(f"    - PCA SVM Accuracy: {pca_lang_results['svm_accuracy']:.4f}")
    print(f"    - VAE Language Purity: {vae_lang_results['language_purity']:.4f}")
    print(f"    - PCA Language Purity: {pca_lang_results['language_purity']:.4f}")
    
    if vae_lang_results['svm_accuracy'] > 0.80:
        print(f"\n✅ Excellent! VAE successfully learns language-discriminative features!")
    elif vae_lang_results['svm_accuracy'] > 0.65:
        print(f"\n✓ Good language separation achieved.")
    else:
        print(f"\n⚠ Consider: longer training or larger latent dimension")


if __name__ == '__main__':
    main()

