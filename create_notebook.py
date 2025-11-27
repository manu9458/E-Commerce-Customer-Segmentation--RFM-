import json

# This script generates the Jupyter Notebook for the project.
# It allows us to recreate the notebook programmatically if needed.

notebook = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# Customer Segmentation with Unsupervised Learning\n",
    "\n",
    "## Objective\n",
    "Our goal is to build a Customer Segmentation model using unsupervised learning for personalized marketing. We'll go through EDA, feature engineering (RFM), K-Means clustering, and finally evaluate our segments.\n",
    "\n",
    "## 1. Import Libraries"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "import matplotlib.pyplot as plt\n",
    "import seaborn as sns\n",
    "from sklearn.preprocessing import StandardScaler\n",
    "from sklearn.cluster import KMeans\n",
    "from sklearn.metrics import silhouette_score\n",
    "from sklearn.decomposition import PCA\n",
    "from sklearn.manifold import TSNE\n",
    "import warnings\n",
    "\n",
    "# Keep the output clean\n",
    "warnings.filterwarnings('ignore')"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 2. Load and Clean Data"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "df = pd.read_csv('data/online_retail_II.csv', encoding='ISO-8859-1')\n",
    "print(f\"Initial shape: {df.shape}\")\n",
    "\n",
    "# We can't segment customers if we don't know who they are, so drop missing IDs\n",
    "df = df.dropna(subset=['Customer ID'])\n",
    "\n",
    "# Filter out cancelled transactions (negative quantity) and any weird zero prices\n",
    "df = df[(df['Quantity'] > 0) & (df['Price'] > 0)]\n",
    "print(f\"Shape after cleaning: {df.shape}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 3. Feature Engineering (RFM)\n",
    "We'll create Recency, Frequency, and Monetary value features."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])\n",
    "df['TotalAmount'] = df['Quantity'] * df['Price']\n",
    "\n",
    "# Set reference date to slightly after the last transaction\n",
    "snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)\n",
    "\n",
    "rfm = df.groupby('Customer ID').agg({\n",
    "    'InvoiceDate': lambda x: (snapshot_date - x.max()).days, # Recency\n",
    "    'Invoice': 'nunique',                                     # Frequency\n",
    "    'TotalAmount': 'sum'                                      # Monetary\n",
    "}).rename(columns={\n",
    "    'InvoiceDate': 'Recency',\n",
    "    'Invoice': 'Frequency',\n",
    "    'TotalAmount': 'Monetary'\n",
    "})\n",
    "\n",
    "rfm.head()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 4. Preprocessing"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Log transformation to handle skewness in the data\n",
    "rfm_log = np.log1p(rfm)\n",
    "\n",
    "# Standardize the features so they have mean=0 and std=1\n",
    "scaler = StandardScaler()\n",
    "rfm_scaled = scaler.fit_transform(rfm_log)\n",
    "rfm_scaled = pd.DataFrame(rfm_scaled, index=rfm.index, columns=rfm.columns)"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 5. Clustering (K-Means)\n",
    "We'll use the Elbow Method and Silhouette Scores to find the optimal K."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "wcss = []\n",
    "sil_scores = []\n",
    "k_range = range(2, 11)\n",
    "\n",
    "for k in k_range:\n",
    "    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)\n",
    "    kmeans.fit(rfm_scaled)\n",
    "    wcss.append(kmeans.inertia_)\n",
    "    sil_scores.append(silhouette_score(rfm_scaled, kmeans.labels_))\n",
    "\n",
    "plt.figure(figsize=(15, 5))\n",
    "plt.subplot(1, 2, 1)\n",
    "plt.plot(k_range, wcss, marker='o')\n",
    "plt.title('Elbow Method')\n",
    "\n",
    "plt.subplot(1, 2, 2)\n",
    "plt.plot(k_range, sil_scores, marker='o', color='orange')\n",
    "plt.title('Silhouette Scores')\n",
    "plt.show()"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## 6. Visualization & Insights"
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "# Based on our analysis, K=2 seems to be the sweet spot\n",
    "best_k = 2\n",
    "kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)\n",
    "clusters = kmeans.fit_predict(rfm_scaled)\n",
    "rfm['Cluster'] = clusters\n",
    "\n",
    "# Visualize with PCA\n",
    "pca = PCA(n_components=2)\n",
    "pca_res = pca.fit_transform(rfm_scaled)\n",
    "plt.figure(figsize=(10, 6))\n",
    "sns.scatterplot(x=pca_res[:, 0], y=pca_res[:, 1], hue=clusters, palette='viridis')\n",
    "plt.title('PCA Clusters')\n",
    "plt.show()\n",
    "\n",
    "# Check the stats for each cluster\n",
    "summary = rfm.groupby('Cluster').mean()\n",
    "summary['Count'] = rfm['Cluster'].value_counts()\n",
    "print(summary)"
   ]
  }
 ],
 "metadata": {
  "kernelspec": {
   "display_name": "Python 3",
   "language": "python",
   "name": "python3"
  },
  "language_info": {
   "codemirror_mode": {
    "name": "ipython",
    "version": 3
   },
   "file_extension": ".py",
   "mimetype": "text/x-python",
   "name": "python",
   "nbconvert_exporter": "python",
   "pygments_lexer": "ipython3",
   "version": "3.8.5"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 4
}

with open('Customer_Segmentation.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)
