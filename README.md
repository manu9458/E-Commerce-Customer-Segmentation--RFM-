# Customer Segmentation Project

This project performs customer segmentation using unsupervised learning (K-Means) on E-Commerce data.

## Project Structure

- **Customer_Segmentation.ipynb**: Jupyter Notebook containing the full analysis, from EDA to Clustering and Visualization.
- **dashboard.html**: A standalone HTML dashboard to visualize the results and segment profiles. Open this file in any web browser.
- **analysis.py**: Python script that performs the analysis and generates the assets and insights.
- **data/**: Contains the dataset (`online_retail_II.csv`) and processed data.
- **assets/**: Contains generated plots (Elbow method, Silhouette scores, PCA/t-SNE visualizations).
- **insights.json**: JSON file containing the summary statistics of the clusters.

## How to Run

1.  **Notebook**: Open `Customer_Segmentation.ipynb` in Jupyter Lab or VS Code to explore the code and analysis.
2.  **Dashboard**: Open `dashboard.html` in your browser to view the summary dashboard.
3.  **Reproduction**: Run `python analysis.py` to re-run the analysis and regenerate the assets and insights.

## Insights

The model identified 2 distinct customer segments:
- **Cluster 0 (Champions/Loyal)**: High frequency, high monetary value, and recent purchases.
- **Cluster 1 (At Risk/Lost)**: Low frequency, low monetary value, and haven't purchased in a long time.

## Requirements
- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
