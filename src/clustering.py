# Clustering module
import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap


def perform_kmeans_clustering(features, n_clusters=10, random_state=42):
    """
    Perform K-Means clustering
    
    Args:
        features: Feature matrix (n_samples, n_features)
        n_clusters: Number of clusters
        random_state: Random seed
    
    Returns:
        cluster_labels: Cluster assignments
        kmeans_model: Fitted KMeans model
    """
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(features_scaled)
    
    return cluster_labels, kmeans


def perform_agglomerative_clustering(features, n_clusters=10, linkage='ward'):
    """
    Perform Agglomerative (Hierarchical) Clustering
    
    Args:
        features: Feature matrix
        n_clusters: Number of clusters
        linkage: Linkage criterion ('ward', 'complete', 'average', 'single')
    
    Returns:
        cluster_labels: Cluster assignments
    """
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
    cluster_labels = agg.fit_predict(features_scaled)
    
    return cluster_labels


def perform_dbscan_clustering(features, eps=0.5, min_samples=5):
    """
    Perform DBSCAN clustering
    
    Args:
        features: Feature matrix
        eps: Maximum distance between samples
        min_samples: Minimum samples in neighborhood
    
    Returns:
        cluster_labels: Cluster assignments (-1 for noise)
    """
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    dbscan = DBSCAN(eps=eps, min_samples=min_samples)
    cluster_labels = dbscan.fit_predict(features_scaled)
    
    return cluster_labels


def pca_baseline(features, n_components=50, n_clusters=10):
    """
    PCA + K-Means baseline
    
    Args:
        features: Original features
        n_components: Number of PCA components
        n_clusters: Number of clusters
    
    Returns:
        cluster_labels: Cluster assignments
        pca_features: PCA-transformed features
    """
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # PCA
    pca = PCA(n_components=min(n_components, features_scaled.shape[1]))
    pca_features = pca.fit_transform(features_scaled)
    
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.4f}")
    
    # K-Means on PCA features
    cluster_labels, _ = perform_kmeans_clustering(pca_features, n_clusters)
    
    return cluster_labels, pca_features


def visualize_clusters_tsne(features, cluster_labels, true_labels=None, 
                             save_path=None, title='t-SNE Visualization'):
    """
    Visualize clusters using t-SNE
    
    Args:
        features: Feature matrix
        cluster_labels: Predicted cluster labels
        true_labels: Ground truth labels (optional)
        save_path: Path to save figure
        title: Plot title
    """
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # t-SNE
    print("Computing t-SNE...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features_scaled)
    
    # Plot
    fig, axes = plt.subplots(1, 2 if true_labels is not None else 1, 
                             figsize=(15 if true_labels is not None else 8, 6))
    
    if true_labels is not None:
        # Plot predicted clusters
        scatter1 = axes[0].scatter(features_2d[:, 0], features_2d[:, 1], 
                                   c=cluster_labels, cmap='tab10', alpha=0.6, s=20)
        axes[0].set_title(f'{title} - Predicted Clusters')
        axes[0].set_xlabel('t-SNE Component 1')
        axes[0].set_ylabel('t-SNE Component 2')
        plt.colorbar(scatter1, ax=axes[0])
        
        # Plot true labels
        unique_labels = list(set(true_labels))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        true_labels_int = [label_to_int[label] for label in true_labels]
        
        scatter2 = axes[1].scatter(features_2d[:, 0], features_2d[:, 1], 
                                   c=true_labels_int, cmap='tab10', alpha=0.6, s=20)
        axes[1].set_title(f'{title} - True Labels')
        axes[1].set_xlabel('t-SNE Component 1')
        axes[1].set_ylabel('t-SNE Component 2')
        plt.colorbar(scatter2, ax=axes[1])
    else:
        ax = axes if isinstance(axes, plt.Axes) else axes[0]
        scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], 
                            c=cluster_labels, cmap='tab10', alpha=0.6, s=20)
        ax.set_title(title)
        ax.set_xlabel('t-SNE Component 1')
        ax.set_ylabel('t-SNE Component 2')
        plt.colorbar(scatter, ax=ax)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    return features_2d


def visualize_clusters_umap(features, cluster_labels, true_labels=None, 
                            save_path=None, title='UMAP Visualization'):
    """
    Visualize clusters using UMAP
    
    Args:
        features: Feature matrix
        cluster_labels: Predicted cluster labels
        true_labels: Ground truth labels (optional)
        save_path: Path to save figure
        title: Plot title
    """
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # UMAP
    print("Computing UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    features_2d = reducer.fit_transform(features_scaled)
    
    # Plot
    fig, axes = plt.subplots(1, 2 if true_labels is not None else 1, 
                             figsize=(15 if true_labels is not None else 8, 6))
    
    if true_labels is not None:
        # Plot predicted clusters
        scatter1 = axes[0].scatter(features_2d[:, 0], features_2d[:, 1], 
                                   c=cluster_labels, cmap='tab10', alpha=0.6, s=20)
        axes[0].set_title(f'{title} - Predicted Clusters')
        axes[0].set_xlabel('UMAP Component 1')
        axes[0].set_ylabel('UMAP Component 2')
        plt.colorbar(scatter1, ax=axes[0])
        
        # Plot true labels
        unique_labels = list(set(true_labels))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        true_labels_int = [label_to_int[label] for label in true_labels]
        
        scatter2 = axes[1].scatter(features_2d[:, 0], features_2d[:, 1], 
                                   c=true_labels_int, cmap='tab10', alpha=0.6, s=20)
        axes[1].set_title(f'{title} - True Labels')
        axes[1].set_xlabel('UMAP Component 1')
        axes[1].set_ylabel('UMAP Component 2')
        plt.colorbar(scatter2, ax=axes[1])
    else:
        ax = axes if isinstance(axes, plt.Axes) else axes[0]
        scatter = ax.scatter(features_2d[:, 0], features_2d[:, 1], 
                            c=cluster_labels, cmap='tab10', alpha=0.6, s=20)
        ax.set_title(title)
        ax.set_xlabel('UMAP Component 1')
        ax.set_ylabel('UMAP Component 2')
        plt.colorbar(scatter, ax=ax)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()
    
    return features_2d


def visualize_latent_space_2d(latent_features, labels, languages=None, 
                               save_path=None, title='Latent Space'):
    """
    Visualize 2D latent space with labels and languages
    
    Args:
        latent_features: 2D latent representations
        labels: Genre labels
        languages: Language labels (optional)
        save_path: Path to save figure
        title: Plot title
    """
    unique_labels = list(set(labels))
    label_to_int = {label: i for i, label in enumerate(unique_labels)}
    labels_int = [label_to_int[label] for label in labels]
    
    if languages is not None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Plot by genre
        scatter1 = axes[0].scatter(latent_features[:, 0], latent_features[:, 1], 
                                   c=labels_int, cmap='tab10', alpha=0.6, s=30)
        axes[0].set_title(f'{title} - By Genre')
        axes[0].set_xlabel('Latent Dimension 1')
        axes[0].set_ylabel('Latent Dimension 2')
        cbar1 = plt.colorbar(scatter1, ax=axes[0])
        cbar1.set_ticks(range(len(unique_labels)))
        cbar1.set_ticklabels(unique_labels)
        
        # Plot by language
        unique_langs = list(set(languages))
        lang_to_int = {lang: i for i, lang in enumerate(unique_langs)}
        langs_int = [lang_to_int[lang] for lang in languages]
        
        scatter2 = axes[1].scatter(latent_features[:, 0], latent_features[:, 1], 
                                   c=langs_int, cmap='viridis', alpha=0.6, s=30)
        axes[1].set_title(f'{title} - By Language')
        axes[1].set_xlabel('Latent Dimension 1')
        axes[1].set_ylabel('Latent Dimension 2')
        cbar2 = plt.colorbar(scatter2, ax=axes[1])
        cbar2.set_ticks(range(len(unique_langs)))
        cbar2.set_ticklabels(unique_langs)
    else:
        fig, ax = plt.subplots(figsize=(10, 8))
        scatter = ax.scatter(latent_features[:, 0], latent_features[:, 1], 
                            c=labels_int, cmap='tab10', alpha=0.6, s=30)
        ax.set_title(title)
        ax.set_xlabel('Latent Dimension 1')
        ax.set_ylabel('Latent Dimension 2')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_ticks(range(len(unique_labels)))
        cbar.set_ticklabels(unique_labels)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to {save_path}")
    
    plt.show()


def plot_cluster_distribution(cluster_labels, true_labels, languages=None, save_path=None):
    """
    Plot distribution of true labels and languages across clusters
    
    Args:
        cluster_labels: Predicted cluster assignments
        true_labels: Ground truth genre labels
        languages: Language labels (optional)
        save_path: Path to save figure
    """
    n_clusters = len(set(cluster_labels))
    
    if languages is not None:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # Genre distribution
        genre_distribution = {}
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_genres = [true_labels[i] for i in range(len(true_labels)) if mask[i]]
            genre_counts = {}
            for genre in cluster_genres:
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
            genre_distribution[cluster_id] = genre_counts
        
        # Create heatmap data for genres
        unique_genres = sorted(set(true_labels))
        heatmap_data_genre = np.zeros((len(unique_genres), n_clusters))
        
        for cluster_id, genres in genre_distribution.items():
            for i, genre in enumerate(unique_genres):
                heatmap_data_genre[i, cluster_id] = genres.get(genre, 0)
        
        sns.heatmap(heatmap_data_genre, annot=True, fmt='.0f', cmap='YlOrRd', 
                    xticklabels=range(n_clusters), yticklabels=unique_genres, ax=axes[0])
        axes[0].set_title('Genre Distribution Across Clusters')
        axes[0].set_xlabel('Cluster ID')
        axes[0].set_ylabel('Genre')
        
        # Language distribution
        lang_distribution = {}
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_langs = [languages[i] for i in range(len(languages)) if mask[i]]
            lang_counts = {}
            for lang in cluster_langs:
                lang_counts[lang] = lang_counts.get(lang, 0) + 1
            lang_distribution[cluster_id] = lang_counts
        
        # Create heatmap data for languages
        unique_langs = sorted(set(languages))
        heatmap_data_lang = np.zeros((len(unique_langs), n_clusters))
        
        for cluster_id, langs in lang_distribution.items():
            for i, lang in enumerate(unique_langs):
                heatmap_data_lang[i, cluster_id] = langs.get(lang, 0)
        
        sns.heatmap(heatmap_data_lang, annot=True, fmt='.0f', cmap='YlGnBu', 
                    xticklabels=range(n_clusters), yticklabels=unique_langs, ax=axes[1])
        axes[1].set_title('Language Distribution Across Clusters')
        axes[1].set_xlabel('Cluster ID')
        axes[1].set_ylabel('Language')
    else:
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # Genre distribution only
        genre_distribution = {}
        for cluster_id in range(n_clusters):
            mask = cluster_labels == cluster_id
            cluster_genres = [true_labels[i] for i in range(len(true_labels)) if mask[i]]
            genre_counts = {}
            for genre in cluster_genres:
                genre_counts[genre] = genre_counts.get(genre, 0) + 1
            genre_distribution[cluster_id] = genre_counts
        
        unique_genres = sorted(set(true_labels))
        heatmap_data = np.zeros((len(unique_genres), n_clusters))
        
        for cluster_id, genres in genre_distribution.items():
            for i, genre in enumerate(unique_genres):
                heatmap_data[i, cluster_id] = genres.get(genre, 0)
        
        sns.heatmap(heatmap_data, annot=True, fmt='.0f', cmap='YlOrRd', 
                    xticklabels=range(n_clusters), yticklabels=unique_genres, ax=ax)
        ax.set_title('Genre Distribution Across Clusters')
        ax.set_xlabel('Cluster ID')
        ax.set_ylabel('Genre')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved distribution plot to {save_path}")
    
    plt.show()