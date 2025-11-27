# Project Report: Customer Segmentation Analysis

## 1. Navigation Guide: How to Find Everything

This project is organized to provide both technical details and business insights. Here is where you can find each component:

*   **Interactive Dashboard**: Open `dashboard.html` in your web browser. This provides a high-level view of the segments and visualizations.
*   **Detailed Analysis Code**: Open `Customer_Segmentation.ipynb` (Jupyter Notebook) to see the step-by-step Python code, data exploration, and detailed plots.
*   **Automated Script**: `analysis.py` is the script that ran the entire pipeline. You can run this to regenerate results.
*   **Summary Data**: `insights.json` contains the raw numbers (averages for Recency, Frequency, Monetary) for each cluster.
*   **Visualizations**: Check the `assets/` folder for individual image files of the Elbow Method, Silhouette Scores, and Cluster Maps.

## 2. Methodology: How We Performed the Analysis

We followed a rigorous unsupervised learning workflow to ensure robust results:

### Step 1: Data Preparation
*   **Source**: We used the `online_retail_II.csv` dataset.
*   **Cleaning**: We removed rows with missing `Customer ID` to ensure we could track individual behavior. We also filtered out cancelled transactions (negative Quantity) and invalid prices.

### Step 2: Feature Engineering (RFM)
We transformed raw transaction data into behavioral metrics using the **RFM** framework:
*   **Recency (R)**: Days since the last purchase. (Lower is better)
*   **Frequency (F)**: Total number of unique invoices/orders. (Higher is better)
*   **Monetary (M)**: Total money spent. (Higher is better)

### Step 3: Preprocessing
*   **Log Transformation**: RFM data is often highly skewed (a few customers buy A LOT, most buy a little). We applied a log transformation to normalize the distributions.
*   **Scaling**: We used `StandardScaler` to ensure all features contributed equally to the distance calculations in clustering.

### Step 4: Clustering (K-Means)
*   We used the **K-Means** algorithm, which groups data points into $K$ clusters by minimizing the distance between points and their cluster center.
*   **Finding K**: We tested $K$ from 2 to 10.
    *   **Elbow Method**: Looked for the "elbow" where adding more clusters gives diminishing returns in reducing variance.
    *   **Silhouette Score**: Measured how similar an object is to its own cluster (cohesion) compared to other clusters (separation).
    *   **Result**: We selected **K=2** as it provided the clearest separation and highest silhouette score.

### Step 5: Visualization
*   **PCA (Principal Component Analysis)**: Reduced the data to 2 dimensions to visualize the clusters on a 2D plane.
*   **t-SNE**: Used for a non-linear projection to see if distinct islands of customers formed.

## 3. Findings & Business Impact

The model successfully identified two distinct customer personas. Here is the impact and strategy for each:

### Cluster 0: "Champions / Loyal Customers"
*   **Profile**:
    *   **Recency**: ~51 days (They bought recently).
    *   **Frequency**: ~12.6 orders (They buy often).
    *   **Monetary**: ~$6,619 (They spend a lot).
    *   **Size**: ~40% of the customer base.
*   **Business Impact**: These are your most valuable assets. Losing them would significantly hurt revenue.
*   **Actionable Strategy**:
    *   **VIP Programs**: Invite them to a loyalty tier with exclusive perks.
    *   **Early Access**: Give them first dibs on new products.
    *   **Referral Bonuses**: Incentivize them to bring in friends, as they are likely brand advocates.

### Cluster 1: "At Risk / Dormant Customers"
*   **Profile**:
    *   **Recency**: ~301 days (Haven't bought in almost a year).
    *   **Frequency**: ~2.1 orders (Rarely bought).
    *   **Monetary**: ~$616 (Low spend).
    *   **Size**: ~60% of the customer base.
*   **Business Impact**: This represents a large portion of potential revenue that is currently untapped or lost.
*   **Actionable Strategy**:
    *   **Win-Back Campaigns**: Send personalized emails with "We Miss You" discounts.
    *   **Surveys**: Send a feedback form to understand why they stopped buying.
    *   **Flash Sales**: Create urgency to trigger a new purchase and re-activate them.

## Summary
By treating these two groups differently, you can optimize your marketing budget—spending retention dollars on the Champions and re-engagement dollars on the At-Risk group—rather than sending the same generic message to everyone.
