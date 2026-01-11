"""
Language Clustering Task: English vs Bangla Separation
Dedicated task for analyzing how well VAE separates English and Bangla music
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
from src.clustering import perform_kmeans_clustering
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
RESULTS_DIR = 'results/language_clustering'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(f'{RESULTS_DIR}/visualizations', exist_ok=True)

# Hyperparameters
BATCH_SIZE = 32
LATENT_DIM = 32
HIDDEN_DIMS = [256, 128]
LEARNING_RATE = 0.001
EPOCHS = 50

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def main():
    print("="*80)
    print("LANGUAGE CLUSTERING: English vs Bangla Separation Analysis")
    print("="*80)
    
    # Step 1: Load Dataset
    print("\n[1/5] Loading dataset...")
    dataset = HybridMusicDataset(
        audio_root=AUDIO_ROOT,
        metadata_path=METADATA_PATH,
        sr=22050,
        duration=30,
        n_mfcc=40
    )
    
    print(f"Total samples: {len(dataset)}")
    
    # Prepare features
    data_dict = prepare_dataset_features(dataset, use_spectrogram=False)
    features = data_dict['features']
    labels = data_dict['labels']
    languages = data_dict['languages']
    
    # Language statistics
    from collections import Counter
    lang_counts = Counter(languages)
    print(f"\nLanguage distribution:")
    for lang, count in lang_counts.items():
        print(f"  {lang}: {count} tracks ({count/len(languages)*100:.1f}%)")
    
    # Step 2: Train VAE for Language Separation
    print("\n[2/5] Training VAE for language-aware representation learning...")
    input_dim = features.shape[1]
    
    vae_model = BasicVAE(
        input_dim=input_dim,
        latent_dim=LATENT_DIM,
        hidden_dims=HIDDEN_DIMS
    ).to(device)
    
    optimizer = optim.Adam(vae_model.parameters(), lr=LEARNING_RATE)
    
    features_tensor = torch.FloatTensor(features)
    dataloader = DataLoader(features_tensor, batch_size=BATCH_SIZE, shuffle=True)
    
    losses = train_vae(vae_model, dataloader, optimizer, device, epochs=EPOCHS)
    
    # Extract latent features
    latent_features = extract_latent_representations(vae_model, dataloader, device)
    
    # Step 3: Baseline Comparison - PCA
    print("\n[3/5] Comparing with PCA baseline...")
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    pca = PCA(n_components=LATENT_DIM)
    pca_features = pca.fit_transform(features_scaled)
    
    # Step 4: Language Separation Analysis
    print("\n[4/5] Analyzing language separation...")
    
    # Analyze VAE
    vae_lang_results = evaluate_language_separation(
        latent_features,
        languages,
        method_name="VAE"
    )
    
    # Analyze PCA
    pca_lang_results = evaluate_language_separation(
        pca_features,
        languages,
        method_name="PCA"
    )
    
    # Analyze raw features
    print("\n[Baseline] Raw Features:")
    raw_lang_results = evaluate_language_separation(
        features,
        languages,
        method_name="Raw MFCC"
    )
    
    # Step 5: Comprehensive Visualizations
    print("\n[5/5] Creating comprehensive visualizations...")
    
    # Language separation visualization - VAE
    print("\nVisualizing VAE language separation...")
    visualize_language_separation(
        latent_features,
        languages,
        save_path=f'{RESULTS_DIR}/visualizations/language_separation_vae.png',
        title='VAE: English vs Bangla Separation'
    )
    
    # Language separation visualization - PCA
    print("\nVisualizing PCA language separation...")
    visualize_language_separation(
        pca_features,
        languages,
        save_path=f'{RESULTS_DIR}/visualizations/language_separation_pca.png',
        title='PCA: English vs Bangla Separation'
    )
    
    # Confusion matrices
    print("\nPlotting confusion matrices...")
    
    plt.figure(figsize=(16, 5))
    
    # VAE confusion matrix
    plt.subplot(1, 3, 1)
    sns_plot = plt.gca()
    import seaborn as sns
    sns.heatmap(vae_lang_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Blues', xticklabels=sorted(set(languages)), 
                yticklabels=sorted(set(languages)), ax=sns_plot)
    plt.title('VAE Classification', fontweight='bold')
    plt.ylabel('True Language')
    plt.xlabel('Predicted Language')
    
    # PCA confusion matrix
    plt.subplot(1, 3, 2)
    sns_plot = plt.gca()
    sns.heatmap(pca_lang_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Greens', xticklabels=sorted(set(languages)), 
                yticklabels=sorted(set(languages)), ax=sns_plot)
    plt.title('PCA Classification', fontweight='bold')
    plt.ylabel('True Language')
    plt.xlabel('Predicted Language')
    
    # Raw features confusion matrix
    plt.subplot(1, 3, 3)
    sns_plot = plt.gca()
    sns.heatmap(raw_lang_results['confusion_matrix'], annot=True, fmt='d', 
                cmap='Oranges', xticklabels=sorted(set(languages)), 
                yticklabels=sorted(set(languages)), ax=sns_plot)
    plt.title('Raw MFCC Classification', fontweight='bold')
    plt.ylabel('True Language')
    plt.xlabel('Predicted Language')
    
    plt.tight_layout()
    plt.savefig(f'{RESULTS_DIR}/visualizations/confusion_matrices_all.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Compare all methods
    print("\nComparing all methods...")
    comparison_df = compare_language_separation_across_methods(
        {
            'Raw MFCC': raw_lang_results,
            'PCA': pca_lang_results,
            'VAE': vae_lang_results
        },
        save_path=f'{RESULTS_DIR}/visualizations/language_separation_comparison.png'
    )
    
    # Genre-wise language analysis
    print("\nAnalyzing language distribution per genre...")
    
    # Cluster by language (k=2)
    from sklearn.cluster import KMeans
    scaler_vae = StandardScaler()
    latent_scaled = scaler_vae.fit_transform(latent_features)
    kmeans = KMeans(n_clusters=2, random_state=42)
    lang_clusters = kmeans.fit_predict(latent_scaled)
    
    genre_lang_df = analyze_per_genre_language_distribution(
        lang_clusters,
        labels,
        languages,
        save_path=f'{RESULTS_DIR}/visualizations/genre_language_distribution.png'
    )
    
    # Save results
    print("\nSaving results...")
    
    # Save comparison
    comparison_df.to_csv(f'{RESULTS_DIR}/language_separation_comparison.csv', index=False)
    
    # Save genre-language distribution
    genre_lang_df.to_csv(f'{RESULTS_DIR}/genre_language_distribution.csv', index=False)
    
    # Save detailed report
    with open(f'{RESULTS_DIR}/language_clustering_report.txt', 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("LANGUAGE CLUSTERING ANALYSIS REPORT\n")
        f.write("English vs Bangla Music Separation\n")
        f.write("="*80 + "\n\n")
        
        f.write("DATASET STATISTICS\n")
        f.write("-"*80 + "\n")
        for lang, count in lang_counts.items():
            f.write(f"{lang}: {count} tracks ({count/len(languages)*100:.1f}%)\n")
        f.write(f"\n")
        
        f.write("="*80 + "\n")
        f.write("LANGUAGE SEPARATION RESULTS\n")
        f.write("="*80 + "\n\n")
        
        methods = ['Raw MFCC', 'PCA', 'VAE']
        results = [raw_lang_results, pca_lang_results, vae_lang_results]
        
        for method, result in zip(methods, results):
            f.write(f"\n{method}:\n")
            f.write(f"  Logistic Regression Accuracy: {result['lr_accuracy']:.4f} ± {result['lr_std']:.4f}\n")
            f.write(f"  SVM Accuracy:                  {result['svm_accuracy']:.4f} ± {result['svm_std']:.4f}\n")
            f.write(f"  Random Forest Accuracy:        {result['rf_accuracy']:.4f} ± {result['rf_std']:.4f}\n")
            f.write(f"  Language Clustering Purity:    {result['language_purity']:.4f}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("KEY FINDINGS\n")
        f.write("="*80 + "\n\n")
        
        best_svm_idx = np.argmax([r['svm_accuracy'] for r in results])
        best_purity_idx = np.argmax([r['language_purity'] for r in results])
        
        f.write(f"Best SVM Classification: {methods[best_svm_idx]} ({results[best_svm_idx]['svm_accuracy']:.4f})\n")
        f.write(f"Best Language Purity: {methods[best_purity_idx]} ({results[best_purity_idx]['language_purity']:.4f})\n\n")
        
        if best_svm_idx == 2:  # VAE
            improvement = (vae_lang_results['svm_accuracy'] - raw_lang_results['svm_accuracy']) / raw_lang_results['svm_accuracy'] * 100
            f.write(f"VAE improves classification by {improvement:.1f}% over raw features\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("CONCLUSION\n")
        f.write("="*80 + "\n\n")
        
        if vae_lang_results['svm_accuracy'] > 0.7:
            f.write("✓ VAE successfully learns language-discriminative features\n")
        else:
            f.write("⚠ VAE shows moderate language separation\n")
        
        if vae_lang_results['language_purity'] > 0.7:
            f.write("✓ Natural clustering aligns well with language boundaries\n")
        else:
            f.write("⚠ Language information is mixed in natural clusters\n")
    
    # Save model
    torch.save(vae_model.state_dict(), f'{RESULTS_DIR}/vae_language_model.pth')
    np.save(f'{RESULTS_DIR}/vae_latent_features.npy', latent_features)
    
    print("\n" + "="*80)
    print("LANGUAGE CLUSTERING TASK COMPLETED!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("\nSummary:")
    print(f"  VAE SVM Accuracy:        {vae_lang_results['svm_accuracy']:.4f}")
    print(f"  PCA SVM Accuracy:        {pca_lang_results['svm_accuracy']:.4f}")
    print(f"  Raw MFCC SVM Accuracy:   {raw_lang_results['svm_accuracy']:.4f}")
    print(f"\n  VAE Language Purity:     {vae_lang_results['language_purity']:.4f}")
    print(f"  PCA Language Purity:     {pca_lang_results['language_purity']:.4f}")
    print(f"  Raw MFCC Purity:         {raw_lang_results['language_purity']:.4f}")
    
    if vae_lang_results['svm_accuracy'] > max(pca_lang_results['svm_accuracy'], raw_lang_results['svm_accuracy']):
        print("\n✓ VAE achieves BEST language separation!")
    else:
        print("\n⚠ Consider hyperparameter tuning for better separation")


if __name__ == '__main__':
    import seaborn as sns
    main()