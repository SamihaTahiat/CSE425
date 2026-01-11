"""
Quick Test Script
Test dataset loading and basic functionality before running full pipeline
"""


import os
import sys
import torch
import numpy as np
from torch.utils.data import DataLoader


print("="*80)
print("VAE Music Clustering - Quick Test")
print("="*80)


# Test 1: Check Python environment
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device: {torch.cuda.get_device_name(0)}")


# Test 2: Check directory structure
print("\n[Test 2] Directory Structure")
required_dirs = {
    'data/audio': 'Audio files directory',
    'src': 'Source code directory'
}


all_dirs_exist = True
for dir_path, description in required_dirs.items():
    exists = os.path.exists(dir_path)
    status = "✓" if exists else "✗"
    print(f"{status} {dir_path:30s} {description}")
    if not exists:
        all_dirs_exist = False


if not all_dirs_exist:
    print("\n⚠ WARNING: Some required directories are missing!")
else:
    print("\n✓ All required directories found")


# Test 3: Check dataset
print("\n[Test 3] Dataset Loading")
try:
    from src.dataset import HybridMusicDataset
   
    AUDIO_ROOT = 'data/audio'
    METADATA_PATH = 'data/lyrics/updated_metadata.csv'
   
    if os.path.exists(AUDIO_ROOT):
        # Count audio files
        audio_count = 0
        for root, dirs, files in os.walk(AUDIO_ROOT):
            audio_count += len([f for f in files if f.endswith(('.wav', '.mp3', '.flac'))])
       
        print(f"Found {audio_count} audio files")
       
        if audio_count > 0:
            print("Loading dataset (this may take a moment)...")
            dataset = HybridMusicDataset(
                audio_root=AUDIO_ROOT,
                metadata_path=METADATA_PATH,
                sr=22050,
                duration=10,  # Short duration for testing
                n_mfcc=20     # Fewer MFCCs for testing
            )
           
            print(f"✓ Dataset loaded successfully")
            print(f"  Total samples: {len(dataset)}")
            print(f"  Genres: {len(set(dataset.labels))}")
            print(f"  Languages: {set(dataset.languages)}")
           
            # Test loading a sample
            print("\nTesting sample loading...")
            sample = dataset[0]
            print(f"✓ Sample loaded successfully")
            print(f"  Genre: {sample['label']}")
            print(f"  Language: {sample['language']}")
            print(f"  MFCC shape: {sample['mfcc'].shape}")
           
        else:
            print("✗ No audio files found in data/audio/")
            print("  Please download the dataset from Kaggle")
    else:
        print(f"✗ Directory not found: {AUDIO_ROOT}")
       
except Exception as e:
    print(f"✗ Error loading dataset: {e}")
    import traceback
    traceback.print_exc()


# Test 4: Check VAE model
print("\n[Test 4] VAE Model")
try:
    from src.vae import BasicVAE
   
    input_dim = 80  # 40 MFCCs * 2 (mean + std)
    latent_dim = 32
   
    model = BasicVAE(input_dim=input_dim, latent_dim=latent_dim)
    print(f"✓ BasicVAE initialized successfully")
   
    # Test forward pass
    batch_size = 4
    x = torch.randn(batch_size, input_dim)
    recon, mu, logvar = model(x)
   
    print(f"✓ Forward pass successful")
    print(f"  Input shape: {x.shape}")
    print(f"  Latent shape: {mu.shape}")
    print(f"  Output shape: {recon.shape}")
   
except Exception as e:
    print(f"✗ Error with VAE model: {e}")
    import traceback
    traceback.print_exc()


# Test 5: Check clustering functions
print("\n[Test 5] Clustering Functions")
try:
    from src.clustering import perform_kmeans_clustering
    from src.evaluation import evaluate_clustering
   
    # Create dummy data
    n_samples = 100
    n_features = 32
    features = np.random.randn(n_samples, n_features)
   
    # Test K-Means
    clusters, _ = perform_kmeans_clustering(features, n_clusters=5)
    print(f"✓ K-Means clustering successful")
    print(f"  Found {len(set(clusters))} clusters")
   
    # Test evaluation
    dummy_labels = np.random.choice(['A', 'B', 'C', 'D', 'E'], n_samples)
    metrics = evaluate_clustering(features, clusters, dummy_labels)
    print(f"✓ Evaluation metrics computed")
    print(f"  Silhouette Score: {metrics['silhouette_score']:.4f}")
   
except Exception as e:
    print(f"✗ Error with clustering: {e}")
    import traceback
    traceback.print_exc()


# Summary
print("\n" + "="*80)
print("Test Summary")
print("="*80)


if all_dirs_exist and audio_count > 0:
    print("\n✓ System is ready!")
    print("\nYou can now run:")
    print("  python run_all.py        # Run all tasks")
    print("  python easy_task.py      # Run easy task only")
    print("  python medium_task.py    # Run medium task only")
    print("  python hard_task.py      # Run hard task only")
else:
    print("\n⚠ Setup incomplete. Please:")
    if not all_dirs_exist:
        print("  1. Ensure all required directories exist")
    if audio_count == 0:
        print("  2. Download and extract the dataset to data/audio/")
    print("\nDataset URL:")
    print("https://www.kaggle.com/datasets/54cc6c22b355f1e7b55dc72cf9c1cc45c1587bbfca807d240537a54b6727df7b/data")


print("\n" + "="*80 + "\n")
