# Customer Segmentation using K-Means Clustering

This project implements a comprehensive customer segmentation analysis using K-means clustering to group retail store customers based on their purchase history and demographic information.

## Dataset

The analysis uses the `Mall_Customers.csv` dataset which contains the following features:
- **CustomerID**: Unique identifier for each customer
- **Gender**: Customer's gender (Male/Female)
- **Age**: Customer's age in years
- **Annual Income (k$)**: Customer's annual income in thousands of dollars
- **Spending Score (1-100)**: Customer's spending score based on purchase behavior

## Features

The customer segmentation tool provides:

1. **Data Exploration**: Comprehensive exploratory data analysis with visualizations
2. **Automatic Optimal K Detection**: Uses both Elbow method and Silhouette analysis
3. **K-Means Clustering**: Implements the K-means algorithm for customer segmentation
4. **Segment Analysis**: Detailed analysis of each customer segment
5. **Visualizations**: Multiple plots and charts for better understanding
6. **Business Recommendations**: Actionable insights for each segment
7. **Results Export**: Saves results to CSV files for further analysis

## Installation

1. Clone or download this repository
2. Install the required dependencies:

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage

Run the complete analysis with automatic optimal cluster detection:

```python
python customer_segmentation.py
```

### Custom Number of Clusters

To specify a custom number of clusters, modify the main function in `customer_segmentation.py`:

```python
# For 5 clusters
segmentation.run_complete_analysis(n_clusters=5)
```

### Using the CustomerSegmentation Class

You can also use the class directly for more control:

```python
from customer_segmentation import CustomerSegmentation

# Initialize
segmentation = CustomerSegmentation('Mall_Customers.csv')

# Load and explore data
segmentation.load_data()
segmentation.explore_data()

# Preprocess data
segmentation.preprocess_data()

# Find optimal k
optimal_k = segmentation.find_optimal_k()

# Perform clustering
segmentation.perform_clustering(optimal_k)

# Analyze and visualize
segmentation.analyze_segments()
segmentation.visualize_segments()
segmentation.generate_recommendations()

# Save results
segmentation.save_results()
```

## Output Files

The analysis generates several output files:

1. **Visualizations** (PNG files):
   - `data_distributions.png`: Distribution of customer features
   - `correlation_heatmap.png`: Correlation between features
   - `optimal_k_analysis.png`: Elbow method and silhouette analysis
   - `customer_segments.png`: 3D and 2D scatter plots of segments
   - `segment_comparison.png`: Bar charts comparing segment characteristics

2. **Results** (CSV files):
   - `customer_segments_results.csv`: Original data with cluster assignments
   - `segment_summary.csv`: Statistical summary of each segment

## Methodology

### Data Preprocessing
- Feature selection: Age, Annual Income, and Spending Score
- Standardization: Features are scaled to have mean=0 and std=1
- No missing values handling required (clean dataset)

### Clustering Algorithm
- **Algorithm**: K-means clustering
- **Distance Metric**: Euclidean distance
- **Initialization**: K-means++ (default in scikit-learn)
- **Convergence**: Maximum iterations or tolerance-based

### Optimal K Selection
- **Elbow Method**: Plot of inertia vs number of clusters
- **Silhouette Analysis**: Measures cluster quality and cohesion
- **Automatic Selection**: Based on highest silhouette score

## Segment Interpretation

The tool automatically generates business recommendations for each segment based on:

- **Spending Behavior**: High/Medium/Low value customers
- **Income Level**: Premium/Middle/Lower income segments
- **Age Demographics**: Young/Middle-aged/Senior customers
- **Segment Size**: Market share and targeting priority

## Example Output

```
=== SEGMENT PROFILES ===

Segment 0 (39 customers):
  Average Age: 25.5 years
  Average Annual Income: $26.0k
  Average Spending Score: 79.4
  Gender Distribution: {'Female': 25, 'Male': 14}

Segment 1 (81 customers):
  Average Age: 42.7 years
  Average Annual Income: $55.3k
  Average Spending Score: 49.6
  Gender Distribution: {'Female': 48, 'Male': 33}
```

## Business Applications

This segmentation can be used for:

1. **Targeted Marketing**: Customize campaigns for each segment
2. **Product Development**: Design products for specific customer groups
3. **Pricing Strategy**: Implement segment-based pricing
4. **Customer Service**: Provide personalized support
5. **Inventory Management**: Stock products based on segment preferences
6. **Store Layout**: Optimize store design for target segments

## Technical Details

- **Python Version**: 3.7+
- **Key Libraries**: pandas, numpy, matplotlib, seaborn, scikit-learn
- **Algorithm**: K-means clustering with standardized features
- **Visualization**: Multiple plot types for comprehensive analysis
- **Export**: CSV format for further analysis in other tools

## Troubleshooting

1. **Import Errors**: Ensure all dependencies are installed
2. **Memory Issues**: Dataset is small, but reduce max_k if needed
3. **Plot Display**: Ensure matplotlib backend is properly configured
4. **File Permissions**: Ensure write permissions for output files

## Contributing

Feel free to extend this project with:
- Additional clustering algorithms (DBSCAN, Hierarchical)
- More sophisticated feature engineering
- Advanced visualization techniques
- Real-time clustering capabilities
- Web interface for easier usage 