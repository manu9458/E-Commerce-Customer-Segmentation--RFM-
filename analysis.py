import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os
import json
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Configuration ---
DATA_PATH = 'data/online_retail_II.csv'
ASSETS_DIR = 'assets'
PROCESSED_DATA_PATH = 'data/processed_data.csv'
INSIGHTS_PATH = 'insights.json'

def load_and_clean_data(filepath):
    """
    Loads the dataset and performs basic cleaning.
    """
    print("Loading data...")
    
    # Try reading with different encodings just in case
    try:
        df = pd.read_csv(filepath, encoding='ISO-8859-1')
    except:
        df = pd.read_csv(filepath)
    
    print(f"Initial shape: {df.shape}")
    
    # We need Customer IDs to track behavior, so drop rows where it's missing
    df = df.dropna(subset=['Customer ID'])
    
    # Filter out returns (negative quantity) and weird price artifacts
    df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]
    
    print(f"Shape after cleaning: {df.shape}")
    return df

def feature_engineering(df):
    """
    Creates RFM (Recency, Frequency, Monetary) features from transaction data.
    """
    print("Feature Engineering (RFM)...")
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalAmount'] = df['Quantity'] * df['Price']
    
    # Set the reference date to one day after the last transaction in the dataset
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    
    # Group by Customer ID to calculate RFM metrics
    rfm = df.groupby('Customer ID').agg({
        'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency
        'Invoice': 'nunique',                                     # Frequency
        'TotalAmount': 'sum'                                      # Monetary
    }).rename(columns={
        'InvoiceDate': 'Recency',
        'Invoice': 'Frequency',
        'TotalAmount': 'Monetary'
    })
    
    return rfm

def preprocess_data(rfm):
    """
    Log transforms and scales the data for clustering.
    """
    print("Preprocessing...")
    
    # Log transform to handle the heavy skew in monetary and frequency data
    rfm_log = np.log1p(rfm)
    
    # Standardize to mean=0, std=1
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled = pd.DataFrame(rfm_scaled, index=rfm.index, columns=rfm.columns)
    
    return rfm_scaled, rfm_log

def find_optimal_clusters(data):
    """
    Uses Elbow Method and Silhouette Score to find the best K.
    """
    print("Finding optimal clusters...")
    wcss = []
    sil_scores = []
    k_range = range(2, 11)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(data)
        wcss.append(kmeans.inertia_)
        sil_scores.append(silhouette_score(data, kmeans.labels_))
        
    # Save the Elbow plot
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.savefig(f'{ASSETS_DIR}/elbow_method.png')
    plt.close()
    
    # Save the Silhouette plot
    plt.figure(figsize=(10, 5))
    plt.plot(k_range, sil_scores, marker='o', color='orange')
    plt.title('Silhouette Scores')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Silhouette Score')
    plt.savefig(f'{ASSETS_DIR}/silhouette_score.png')
    plt.close()
    
    # Pick the K with the highest silhouette score
    best_k = k_range[np.argmax(sil_scores)]
    print(f"Best K based on Silhouette Score: {best_k}")
    return best_k

def perform_clustering(data, k, original_rfm):
    print(f"Clustering with K={k}...")
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(data)
    
    original_rfm['Cluster'] = clusters
    return original_rfm

def visualize_clusters(data_scaled, clusters):
    print("Visualizing clusters (PCA & t-SNE)...")
    
    # PCA for dimensionality reduction
    pca = PCA(n_components=2)
    pca_res = pca.fit_transform(data_scaled)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=pca_res[:, 0], y=pca_res[:, 1], hue=clusters, palette='viridis', s=50)
    plt.title('Clusters Visualization (PCA)')
    plt.savefig(f'{ASSETS_DIR}/pca_clusters.png')
    plt.close()
    
    # t-SNE (downsample if needed for performance)
    if data_scaled.shape[0] > 5000:
        print("Sampling for t-SNE...")
        indices = np.random.choice(data_scaled.shape[0], 5000, replace=False)
        data_subset = data_scaled.iloc[indices]
        clusters_subset = clusters.iloc[indices]
    else:
        data_subset = data_scaled
        clusters_subset = clusters
        
    tsne = TSNE(n_components=2, random_state=42)
    tsne_res = tsne.fit_transform(data_subset)
    
    plt.figure(figsize=(10, 8))
    sns.scatterplot(x=tsne_res[:, 0], y=tsne_res[:, 1], hue=clusters_subset, palette='viridis', s=50)
    plt.title('Clusters Visualization (t-SNE)')
    plt.savefig(f'{ASSETS_DIR}/tsne_clusters.png')
    plt.close()

def generate_insights(rfm):
    print("Generating insights...")
    
    # Calculate mean metrics for each cluster
    summary = rfm.groupby('Cluster').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'Cluster': 'count'
    }).rename(columns={'Cluster': 'Count'}).reset_index()
    
    summary['Percent'] = (summary['Count'] / summary['Count'].sum()) * 100
    
    # Prepare data for the dashboard/JSON
    profiles = {}
    for i, row in summary.iterrows():
        cluster_id = int(row['Cluster'])
        profiles[cluster_id] = {
            'Recency': round(row['Recency'], 2),
            'Frequency': round(row['Frequency'], 2),
            'Monetary': round(row['Monetary'], 2),
            'Count': int(row['Count']),
            'Percent': round(row['Percent'], 2),
            'Label': 'Unknown' 
        }
        
    # Save insights to JSON
    insights = {
        'summary': profiles,
        'cluster_stats': summary.to_dict(orient='records')
    }
    
    with open(INSIGHTS_PATH, 'w') as f:
        json.dump(insights, f, indent=4)
        
    return summary

def main():
    # Create assets directory if it doesn't exist
    if not os.path.exists(ASSETS_DIR):
        os.makedirs(ASSETS_DIR)
        
    # Run the pipeline
    df = load_and_clean_data(DATA_PATH)
    rfm = feature_engineering(df)
    rfm_scaled, rfm_log = preprocess_data(rfm)
    
    best_k = find_optimal_clusters(rfm_scaled)
    
    rfm_clustered = perform_clustering(rfm_scaled, best_k, rfm)
    
    visualize_clusters(rfm_scaled, rfm_clustered['Cluster'])
    
    summary = generate_insights(rfm_clustered)
    
    print("Analysis Complete.")
    print(summary)
    
    # Save the final processed data
    rfm_clustered.to_csv(PROCESSED_DATA_PATH)

if __name__ == "__main__":
    main()
