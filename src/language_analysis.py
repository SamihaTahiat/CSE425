"""
Language-Based Clustering Analysis
Analyze how well the VAE separates English and Bangla music
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler


def evaluate_language_separation(latent_features, languages, method_name="VAE"):
    """
    Evaluate how well the latent space separates languages
    
    Args:
        latent_features: Latent representations
        languages: Language labels (English/Bangla)
        method_name: Name of the method for reporting
    
    Returns:
        results: Dictionary with separation metrics
    """
    print(f"\n{'='*80}")
    print(f"Language Separation Analysis: {method_name}")
    print(f"{'='*80}")
    
    # Convert language labels to binary
    unique_langs = sorted(set(languages))
    lang_to_int = {lang: i for i, lang in enumerate(unique_langs)}
    language_labels = np.array([lang_to_int[lang] for lang in languages])
    
    print(f"\nLanguages: {unique_langs}")
    print(f"Distribution: {dict(zip(*np.unique(language_labels, return_counts=True)))}")
    
    # Standardize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(latent_features)
    
    results = {}
    
    # 1. Logistic Regression Classification
    print("\n[1] Logistic Regression Classification:")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr_scores = cross_val_score(lr, features_scaled, language_labels, cv=5, scoring='accuracy')
    results['lr_accuracy'] = lr_scores.mean()
    results['lr_std'] = lr_scores.std()
    print(f"    Accuracy: {lr_scores.mean():.4f} (+/- {lr_scores.std():.4f})")
    
    # 2. SVM Classification
    print("\n[2] SVM Classification:")
    svm = SVC(kernel='rbf', random_state=42)
    svm_scores = cross_val_score(svm, features_scaled, language_labels, cv=5, scoring='accuracy')
    results['svm_accuracy'] = svm_scores.mean()
    results['svm_std'] = svm_scores.std()
    print(f"    Accuracy: {svm_scores.mean():.4f} (+/- {svm_scores.std():.4f})")
    
    # 3. Random Forest Classification
    print("\n[3] Random Forest Classification:")
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_scores = cross_val_score(rf, features_scaled, language_labels, cv=5, scoring='accuracy')
    results['rf_accuracy'] = rf_scores.mean()
    results['rf_std'] = rf_scores.std()
    print(f"    Accuracy: {rf_scores.mean():.4f} (+/- {rf_scores.std():.4f})")
    
    # 4. Train final classifier for confusion matrix
    lr.fit(features_scaled, language_labels)
    predictions = lr.predict(features_scaled)
    
    # Confusion Matrix
    cm = confusion_matrix(language_labels, predictions)
    results['confusion_matrix'] = cm
    
    print("\n[4] Confusion Matrix:")
    print(f"    {unique_langs}")
    print(cm)
    
    # Classification Report
    print("\n[5] Classification Report:")
    report = classification_report(language_labels, predictions, 
                                   target_names=unique_langs, 
                                   output_dict=True)
    results['classification_report'] = report
    print(classification_report(language_labels, predictions, target_names=unique_langs))
    
    # Calculate language purity (how pure are the natural clusters)
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=2, random_state=42)
    cluster_labels = kmeans.fit_predict(features_scaled)
    
    # Check which cluster corresponds to which language
    cluster_0_langs = language_labels[cluster_labels == 0]
    cluster_1_langs = language_labels[cluster_labels == 1]
    
    cluster_0_purity = max(np.sum(cluster_0_langs == 0), np.sum(cluster_0_langs == 1)) / len(cluster_0_langs)
    cluster_1_purity = max(np.sum(cluster_1_langs == 0), np.sum(cluster_1_langs == 1)) / len(cluster_1_langs)
    
    overall_purity = (cluster_0_purity * len(cluster_0_langs) + 
                      cluster_1_purity * len(cluster_1_langs)) / len(language_labels)
    
    results['language_purity'] = overall_purity
    
    print(f"\n[6] Natural Language Clustering (K-Means with k=2):")
    print(f"    Cluster 0 purity: {cluster_0_purity:.4f}")
    print(f"    Cluster 1 purity: {cluster_1_purity:.4f}")
    print(f"    Overall purity: {overall_purity:.4f}")
    
    print(f"\n{'='*80}\n")
    
    return results


def visualize_language_separation(latent_features, languages, save_path=None, 
                                  title="Language Separation in Latent Space"):
    """
    Visualize language separation in latent space
    
    Args:
        latent_features: Latent representations
        languages: Language labels
        save_path: Path to save figure
        title: Plot title
    """
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler
    import umap
    
    # Prepare data
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(latent_features)
    
    unique_langs = sorted(set(languages))
    lang_to_int = {lang: i for i, lang in enumerate(unique_langs)}
    lang_colors = [lang_to_int[lang] for lang in languages]
    
    # Create visualizations
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # t-SNE
    print("Computing t-SNE for language visualization...")
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    tsne_features = tsne.fit_transform(features_scaled)
    
    scatter1 = axes[0].scatter(tsne_features[:, 0], tsne_features[:, 1], 
                               c=lang_colors, cmap='RdYlBu', alpha=0.6, s=30)
    axes[0].set_title('t-SNE: Language Separation', fontweight='bold', fontsize=12)
    axes[0].set_xlabel('t-SNE Component 1')
    axes[0].set_ylabel('t-SNE Component 2')
    cbar1 = plt.colorbar(scatter1, ax=axes[0])
    cbar1.set_ticks([0, 1])
    cbar1.set_ticklabels(unique_langs)
    
    # UMAP
    print("Computing UMAP for language visualization...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    umap_features = reducer.fit_transform(features_scaled)
    
    scatter2 = axes[1].scatter(umap_features[:, 0], umap_features[:, 1], 
                               c=lang_colors, cmap='RdYlBu', alpha=0.6, s=30)
    axes[1].set_title('UMAP: Language Separation', fontweight='bold', fontsize=12)
    axes[1].set_xlabel('UMAP Component 1')
    axes[1].set_ylabel('UMAP Component 2')
    cbar2 = plt.colorbar(scatter2, ax=axes[1])
    cbar2.set_ticks([0, 1])
    cbar2.set_ticklabels(unique_langs)
    
    fig.suptitle(title, fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved language separation visualization to {save_path}")
    
    plt.show()
    
    return tsne_features, umap_features


def plot_language_confusion_matrix(confusion_matrix, languages, save_path=None):
    """
    Plot confusion matrix for language classification
    
    Args:
        confusion_matrix: Confusion matrix
        languages: Language labels
        save_path: Path to save figure
    """
    plt.figure(figsize=(8, 6))
    
    sns.heatmap(confusion_matrix, annot=True, fmt='d', cmap='Blues',
                xticklabels=languages, yticklabels=languages,
                cbar_kws={'label': 'Count'})
    
    plt.title('Language Classification Confusion Matrix', fontweight='bold', fontsize=14)
    plt.ylabel('True Language')
    plt.xlabel('Predicted Language')
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    plt.show()


def compare_language_separation_across_methods(results_dict, save_path=None):
    """
    Compare language separation across different methods
    
    Args:
        results_dict: Dictionary mapping method names to their language separation results
        save_path: Path to save comparison plot
    """
    import pandas as pd
    
    # Prepare data
    comparison_data = []
    for method_name, results in results_dict.items():
        comparison_data.append({
            'Method': method_name,
            'LR Accuracy': results['lr_accuracy'],
            'SVM Accuracy': results['svm_accuracy'],
            'RF Accuracy': results['rf_accuracy'],
            'Language Purity': results['language_purity']
        })
    
    df = pd.DataFrame(comparison_data)
    
    # Print table
    print("\n" + "="*80)
    print("LANGUAGE SEPARATION COMPARISON")
    print("="*80)
    print(df.to_string(index=False))
    print("="*80 + "\n")
    
    # Plot comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    methods = df['Method'].values
    x = np.arange(len(methods))
    width = 0.35
    
    # LR Accuracy
    axes[0, 0].bar(x, df['LR Accuracy'], color='steelblue')
    axes[0, 0].set_title('Logistic Regression Accuracy', fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(methods, rotation=45, ha='right')
    axes[0, 0].set_ylim([0, 1])
    axes[0, 0].axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Random')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # SVM Accuracy
    axes[0, 1].bar(x, df['SVM Accuracy'], color='coral')
    axes[0, 1].set_title('SVM Accuracy', fontweight='bold')
    axes[0, 1].set_ylabel('Accuracy')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(methods, rotation=45, ha='right')
    axes[0, 1].set_ylim([0, 1])
    axes[0, 1].axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Random')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # RF Accuracy
    axes[1, 0].bar(x, df['RF Accuracy'], color='mediumseagreen')
    axes[1, 0].set_title('Random Forest Accuracy', fontweight='bold')
    axes[1, 0].set_ylabel('Accuracy')
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(methods, rotation=45, ha='right')
    axes[1, 0].set_ylim([0, 1])
    axes[1, 0].axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Random')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()
    
    # Language Purity
    axes[1, 1].bar(x, df['Language Purity'], color='mediumpurple')
    axes[1, 1].set_title('Language Clustering Purity (K-Means k=2)', fontweight='bold')
    axes[1, 1].set_ylabel('Purity')
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(methods, rotation=45, ha='right')
    axes[1, 1].set_ylim([0, 1])
    axes[1, 1].axhline(y=0.5, color='r', linestyle='--', alpha=0.3, label='Random')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()
    
    plt.suptitle('Language Separation Performance Across Methods', 
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison plot to {save_path}")
    
    plt.show()
    
    return df


def analyze_per_genre_language_distribution(cluster_labels, true_labels, languages, save_path=None):
    """
    Analyze language distribution within each genre
    
    Args:
        cluster_labels: Predicted cluster assignments
        true_labels: Genre labels
        languages: Language labels
        save_path: Path to save figure
    """
    import pandas as pd
    
    # Create DataFrame
    df = pd.DataFrame({
        'cluster': cluster_labels,
        'genre': true_labels,
        'language': languages
    })
    
    # Get unique genres
    unique_genres = sorted(df['genre'].unique())
    
    # Calculate language distribution per genre
    genre_lang_dist = []
    for genre in unique_genres:
        genre_data = df[df['genre'] == genre]
        total = len(genre_data)
        bangla_count = len(genre_data[genre_data['language'] == 'Bangla'])
        english_count = len(genre_data[genre_data['language'] == 'English'])
        
        genre_lang_dist.append({
            'Genre': genre,
            'Bangla': bangla_count,
            'English': english_count,
            'Total': total,
            'Bangla %': (bangla_count / total * 100) if total > 0 else 0,
            'English %': (english_count / total * 100) if total > 0 else 0
        })
    
    dist_df = pd.DataFrame(genre_lang_dist)
    
    print("\n" + "="*80)
    print("LANGUAGE DISTRIBUTION PER GENRE")
    print("="*80)
    print(dist_df.to_string(index=False))
    print("="*80 + "\n")
    
    # Visualize
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Stacked bar chart
    x = np.arange(len(unique_genres))
    width = 0.6
    
    axes[0].bar(x, dist_df['Bangla'], width, label='Bangla', color='#FF6B6B')
    axes[0].bar(x, dist_df['English'], width, bottom=dist_df['Bangla'], 
                label='English', color='#4ECDC4')
    
    axes[0].set_title('Language Distribution by Genre (Count)', fontweight='bold')
    axes[0].set_ylabel('Number of Tracks')
    axes[0].set_xlabel('Genre')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(unique_genres, rotation=45, ha='right')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Percentage bar chart
    axes[1].bar(x, dist_df['Bangla %'], width, label='Bangla', color='#FF6B6B')
    axes[1].bar(x, dist_df['English %'], width, bottom=dist_df['Bangla %'], 
                label='English', color='#4ECDC4')
    
    axes[1].set_title('Language Distribution by Genre (%)', fontweight='bold')
    axes[1].set_ylabel('Percentage')
    axes[1].set_xlabel('Genre')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(unique_genres, rotation=45, ha='right')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')
    axes[1].set_ylim([0, 100])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved genre-language distribution to {save_path}")
    
    plt.show()
    
    return dist_df