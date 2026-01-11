# Evaluation module
import numpy as np
from sklearn.metrics import (
    silhouette_score, 
    calinski_harabasz_score, 
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from collections import Counter


def compute_silhouette_score(features, cluster_labels):
    """
    Compute Silhouette Score
    
    Measures how similar an object is to its own cluster compared to other clusters.
    Range: [-1, 1], Higher is better.
    
    Args:
        features: Feature matrix
        cluster_labels: Cluster assignments
    
    Returns:
        silhouette_score: float
    """
    # Need at least 2 clusters
    if len(set(cluster_labels)) < 2:
        return 0.0
    
    try:
        score = silhouette_score(features, cluster_labels)
        return score
    except:
        return 0.0


def compute_calinski_harabasz_score(features, cluster_labels):
    """
    Compute Calinski-Harabasz Index
    
    Ratio of between-cluster variance to within-cluster variance.
    Higher is better.
    
    Args:
        features: Feature matrix
        cluster_labels: Cluster assignments
    
    Returns:
        ch_score: float
    """
    # Need at least 2 clusters
    if len(set(cluster_labels)) < 2:
        return 0.0
    
    try:
        score = calinski_harabasz_score(features, cluster_labels)
        return score
    except:
        return 0.0


def compute_davies_bouldin_score(features, cluster_labels):
    """
    Compute Davies-Bouldin Index
    
    Average similarity of each cluster with its most similar cluster.
    Lower is better.
    
    Args:
        features: Feature matrix
        cluster_labels: Cluster assignments
    
    Returns:
        db_score: float
    """
    # Need at least 2 clusters
    if len(set(cluster_labels)) < 2:
        return float('inf')
    
    try:
        score = davies_bouldin_score(features, cluster_labels)
        return score
    except:
        return float('inf')


def compute_adjusted_rand_score(true_labels, cluster_labels):
    """
    Compute Adjusted Rand Index (ARI)
    
    Measures similarity between predicted clusters and ground truth labels.
    Range: [-1, 1], Higher is better (1 = perfect match, 0 = random).
    
    Args:
        true_labels: Ground truth labels
        cluster_labels: Predicted cluster assignments
    
    Returns:
        ari_score: float
    """
    # Convert string labels to integers if needed
    if isinstance(true_labels[0], str):
        unique_labels = list(set(true_labels))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        true_labels_int = [label_to_int[label] for label in true_labels]
    else:
        true_labels_int = true_labels
    
    score = adjusted_rand_score(true_labels_int, cluster_labels)
    return score


def compute_normalized_mutual_info(true_labels, cluster_labels):
    """
    Compute Normalized Mutual Information (NMI)
    
    Measures mutual information between predicted clusters and true labels.
    Range: [0, 1], Higher is better.
    
    Args:
        true_labels: Ground truth labels
        cluster_labels: Predicted cluster assignments
    
    Returns:
        nmi_score: float
    """
    # Convert string labels to integers if needed
    if isinstance(true_labels[0], str):
        unique_labels = list(set(true_labels))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        true_labels_int = [label_to_int[label] for label in true_labels]
    else:
        true_labels_int = true_labels
    
    score = normalized_mutual_info_score(true_labels_int, cluster_labels)
    return score


def compute_cluster_purity(true_labels, cluster_labels):
    """
    Compute Cluster Purity
    
    Fraction of the dominant class in each cluster.
    Range: [0, 1], Higher is better.
    
    Args:
        true_labels: Ground truth labels
        cluster_labels: Predicted cluster assignments
    
    Returns:
        purity: float
    """
    # Convert string labels to integers if needed
    if isinstance(true_labels[0], str):
        unique_labels = list(set(true_labels))
        label_to_int = {label: i for i, label in enumerate(unique_labels)}
        true_labels_int = [label_to_int[label] for label in true_labels]
    else:
        true_labels_int = true_labels
    
    # Calculate purity
    total_correct = 0
    unique_clusters = set(cluster_labels)
    
    for cluster_id in unique_clusters:
        # Get all true labels for this cluster
        cluster_mask = np.array(cluster_labels) == cluster_id
        cluster_true_labels = np.array(true_labels_int)[cluster_mask]
        
        # Count the most common label
        if len(cluster_true_labels) > 0:
            most_common_count = Counter(cluster_true_labels).most_common(1)[0][1]
            total_correct += most_common_count
    
    purity = total_correct / len(true_labels)
    return purity


def evaluate_clustering(features, cluster_labels, true_labels=None):
    """
    Comprehensive clustering evaluation
    
    Args:
        features: Feature matrix
        cluster_labels: Predicted cluster assignments
        true_labels: Ground truth labels (optional)
    
    Returns:
        metrics: Dictionary of evaluation metrics
    """
    metrics = {}
    
    # Unsupervised metrics (don't need true labels)
    metrics['silhouette_score'] = compute_silhouette_score(features, cluster_labels)
    metrics['calinski_harabasz_score'] = compute_calinski_harabasz_score(features, cluster_labels)
    metrics['davies_bouldin_score'] = compute_davies_bouldin_score(features, cluster_labels)
    
    # Supervised metrics (need true labels)
    if true_labels is not None:
        metrics['adjusted_rand_score'] = compute_adjusted_rand_score(true_labels, cluster_labels)
        metrics['normalized_mutual_info'] = compute_normalized_mutual_info(true_labels, cluster_labels)
        metrics['cluster_purity'] = compute_cluster_purity(true_labels, cluster_labels)
    
    # Additional info
    metrics['n_clusters'] = len(set(cluster_labels))
    metrics['n_samples'] = len(cluster_labels)
    
    return metrics


def print_metrics(metrics, method_name="Clustering"):
    """
    Pretty print evaluation metrics
    
    Args:
        metrics: Dictionary of metrics
        method_name: Name of the clustering method
    """
    print(f"\n{'='*60}")
    print(f"{method_name} Evaluation Metrics")
    print(f"{'='*60}")
    
    print(f"Number of Clusters: {metrics['n_clusters']}")
    print(f"Number of Samples: {metrics['n_samples']}")
    print()
    
    print("Unsupervised Metrics:")
    print(f"  Silhouette Score:           {metrics['silhouette_score']:.4f} (higher is better)")
    print(f"  Calinski-Harabasz Index:    {metrics['calinski_harabasz_score']:.2f} (higher is better)")
    print(f"  Davies-Bouldin Index:       {metrics['davies_bouldin_score']:.4f} (lower is better)")
    
    if 'adjusted_rand_score' in metrics:
        print()
        print("Supervised Metrics:")
        print(f"  Adjusted Rand Index (ARI):  {metrics['adjusted_rand_score']:.4f} (higher is better)")
        print(f"  Normalized Mutual Info:     {metrics['normalized_mutual_info']:.4f} (higher is better)")
        print(f"  Cluster Purity:             {metrics['cluster_purity']:.4f} (higher is better)")
    
    print(f"{'='*60}\n")


def compare_methods(results_dict):
    """
    Compare multiple clustering methods
    
    Args:
        results_dict: Dictionary mapping method names to their metrics
    
    Returns:
        comparison_df: DataFrame with comparison
    """
    import pandas as pd
    
    comparison_data = []
    
    for method_name, metrics in results_dict.items():
        row = {
            'Method': method_name,
            'Silhouette': metrics['silhouette_score'],
            'Calinski-Harabasz': metrics['calinski_harabasz_score'],
            'Davies-Bouldin': metrics['davies_bouldin_score'],
        }
        
        if 'adjusted_rand_score' in metrics:
            row['ARI'] = metrics['adjusted_rand_score']
            row['NMI'] = metrics['normalized_mutual_info']
            row['Purity'] = metrics['cluster_purity']
        
        comparison_data.append(row)
    
    comparison_df = pd.DataFrame(comparison_data)
    
    print("\n" + "="*80)
    print("COMPARISON OF CLUSTERING METHODS")
    print("="*80)
    print(comparison_df.to_string(index=False))
    print("="*80)
    
    # Highlight best methods
    print("\nBest Methods per Metric:")
    print(f"  Best Silhouette Score: {comparison_df.loc[comparison_df['Silhouette'].idxmax(), 'Method']}")
    print(f"  Best Calinski-Harabasz: {comparison_df.loc[comparison_df['Calinski-Harabasz'].idxmax(), 'Method']}")
    print(f"  Best Davies-Bouldin: {comparison_df.loc[comparison_df['Davies-Bouldin'].idxmin(), 'Method']}")
    
    if 'ARI' in comparison_df.columns:
        print(f"  Best ARI: {comparison_df.loc[comparison_df['ARI'].idxmax(), 'Method']}")
        print(f"  Best NMI: {comparison_df.loc[comparison_df['NMI'].idxmax(), 'Method']}")
        print(f"  Best Purity: {comparison_df.loc[comparison_df['Purity'].idxmax(), 'Method']}")
    
    print()
    
    return comparison_df


def save_metrics_to_csv(metrics_dict, filepath):
    """
    Save metrics to CSV file
    
    Args:
        metrics_dict: Dictionary mapping method names to their metrics
        filepath: Output CSV file path
    """
    import pandas as pd
    
    df = pd.DataFrame.from_dict(metrics_dict, orient='index')
    df.to_csv(filepath)
    print(f"Saved metrics to {filepath}")
    
    return df