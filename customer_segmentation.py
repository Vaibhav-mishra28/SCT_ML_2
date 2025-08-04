import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

class CustomerSegmentation:
    def __init__(self, data_path):
        """
        Initialize the CustomerSegmentation class
        
        Args:
            data_path (str): Path to the CSV file containing customer data
        """
        self.data_path = data_path
        self.data = None
        self.scaled_data = None
        self.kmeans_model = None
        self.optimal_k = None
        self.segments = None
        
    def load_data(self):
        """Load and display basic information about the dataset"""
        try:
            self.data = pd.read_csv(self.data_path)
            print("Dataset loaded successfully!")
            print(f"Dataset shape: {self.data.shape}")
            print("\nFirst 5 rows:")
            print(self.data.head())
            print("\nDataset info:")
            print(self.data.info())
            print("\nBasic statistics:")
            print(self.data.describe())
            return True
        except Exception as e:
            print(f"Error loading data: {e}")
            return False
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n=== EXPLORATORY DATA ANALYSIS ===")
        
        # Check for missing values
        print("\nMissing values:")
        print(self.data.isnull().sum())
        
        # Distribution of numerical variables
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Distribution of Customer Features', fontsize=16)
        
        # Age distribution
        axes[0, 0].hist(self.data['Age'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        axes[0, 0].set_title('Age Distribution')
        axes[0, 0].set_xlabel('Age')
        axes[0, 0].set_ylabel('Frequency')
        
        # Annual Income distribution
        axes[0, 1].hist(self.data['Annual Income (k$)'], bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
        axes[0, 1].set_title('Annual Income Distribution')
        axes[0, 1].set_xlabel('Annual Income (k$)')
        axes[0, 1].set_ylabel('Frequency')
        
        # Spending Score distribution
        axes[1, 0].hist(self.data['Spending Score (1-100)'], bins=20, alpha=0.7, color='salmon', edgecolor='black')
        axes[1, 0].set_title('Spending Score Distribution')
        axes[1, 0].set_xlabel('Spending Score')
        axes[1, 0].set_ylabel('Frequency')
        
        # Gender distribution
        gender_counts = self.data['Gender'].value_counts()
        axes[1, 1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Gender Distribution')
        
        plt.tight_layout()
        plt.savefig('data_distributions.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Correlation analysis
        print("\nCorrelation matrix:")
        correlation_matrix = self.data[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].corr()
        print(correlation_matrix)
        
        # Correlation heatmap
        plt.figure(figsize=(8, 6))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5)
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def preprocess_data(self, features=['Age', 'Annual Income (k$)', 'Spending Score (1-100)']):
        """
        Preprocess the data for clustering
        
        Args:
            features (list): List of features to use for clustering
        """
        print(f"\n=== DATA PREPROCESSING ===")
        print(f"Features selected for clustering: {features}")
        
        # Select features for clustering
        clustering_data = self.data[features].copy()
        
        # Standardize the features
        scaler = StandardScaler()
        self.scaled_data = scaler.fit_transform(clustering_data)
        
        print(f"Data shape after preprocessing: {self.scaled_data.shape}")
        print("Features have been standardized (mean=0, std=1)")
        
        return clustering_data
    
    def find_optimal_k(self, max_k=10):
        """
        Find the optimal number of clusters using the Elbow method and Silhouette analysis
        
        Args:
            max_k (int): Maximum number of clusters to test
        """
        print(f"\n=== FINDING OPTIMAL NUMBER OF CLUSTERS ===")
        
        # Calculate inertia for different k values
        inertias = []
        silhouette_scores = []
        k_range = range(2, max_k + 1)
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.scaled_data)
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.scaled_data, kmeans.labels_))
        
        # Plot Elbow method
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Elbow plot
        ax1.plot(k_range, inertias, 'bo-')
        ax1.set_xlabel('Number of Clusters (k)')
        ax1.set_ylabel('Inertia')
        ax1.set_title('Elbow Method')
        ax1.grid(True, alpha=0.3)
        
        # Silhouette score plot
        ax2.plot(k_range, silhouette_scores, 'ro-')
        ax2.set_xlabel('Number of Clusters (k)')
        ax2.set_ylabel('Silhouette Score')
        ax2.set_title('Silhouette Analysis')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('optimal_k_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Find optimal k based on silhouette score
        optimal_k = k_range[np.argmax(silhouette_scores)]
        self.optimal_k = optimal_k
        
        print(f"Optimal number of clusters based on silhouette score: {optimal_k}")
        print(f"Silhouette scores: {dict(zip(k_range, silhouette_scores))}")
        
        return optimal_k
    
    def perform_clustering(self, n_clusters=None):
        """
        Perform K-means clustering
        
        Args:
            n_clusters (int): Number of clusters. If None, uses optimal_k
        """
        if n_clusters is None:
            n_clusters = self.optimal_k
        
        print(f"\n=== PERFORMING K-MEANS CLUSTERING ===")
        print(f"Number of clusters: {n_clusters}")
        
        # Perform K-means clustering
        self.kmeans_model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = self.kmeans_model.fit_predict(self.scaled_data)
        
        # Add cluster labels to the original data
        self.data['Cluster'] = cluster_labels
        self.segments = cluster_labels
        
        print("Clustering completed successfully!")
        print(f"Cluster distribution:")
        print(self.data['Cluster'].value_counts().sort_index())
        
        return cluster_labels
    
    def analyze_segments(self):
        """Analyze the characteristics of each customer segment"""
        print(f"\n=== SEGMENT ANALYSIS ===")
        
        # Calculate segment statistics
        segment_stats = self.data.groupby('Cluster').agg({
            'Age': ['mean', 'std', 'min', 'max'],
            'Annual Income (k$)': ['mean', 'std', 'min', 'max'],
            'Spending Score (1-100)': ['mean', 'std', 'min', 'max'],
            'Gender': 'count'
        }).round(2)
        
        print("Segment Statistics:")
        print(segment_stats)
        
        # Segment profiles
        print("\n=== SEGMENT PROFILES ===")
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            print(f"\nSegment {cluster} ({len(cluster_data)} customers):")
            print(f"  Average Age: {cluster_data['Age'].mean():.1f} years")
            print(f"  Average Annual Income: ${cluster_data['Annual Income (k$)'].mean():.1f}k")
            print(f"  Average Spending Score: {cluster_data['Spending Score (1-100)'].mean():.1f}")
            print(f"  Gender Distribution: {cluster_data['Gender'].value_counts().to_dict()}")
        
        return segment_stats
    
    def visualize_segments(self):
        """Create visualizations for the customer segments"""
        print(f"\n=== SEGMENT VISUALIZATION ===")
        
        # 3D scatter plot
        fig = plt.figure(figsize=(15, 10))
        
        # Create 3D scatter plot
        ax1 = fig.add_subplot(221, projection='3d')
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray']
        
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            ax1.scatter(cluster_data['Age'], 
                       cluster_data['Annual Income (k$)'], 
                       cluster_data['Spending Score (1-100)'],
                       c=colors[cluster % len(colors)], 
                       label=f'Segment {cluster}',
                       alpha=0.7, s=50)
        
        ax1.set_xlabel('Age')
        ax1.set_ylabel('Annual Income (k$)')
        ax1.set_zlabel('Spending Score')
        ax1.set_title('3D Customer Segments')
        ax1.legend()
        
        # 2D scatter plots
        ax2 = fig.add_subplot(222)
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            ax2.scatter(cluster_data['Age'], cluster_data['Annual Income (k$)'],
                       c=colors[cluster % len(colors)], label=f'Segment {cluster}',
                       alpha=0.7, s=50)
        ax2.set_xlabel('Age')
        ax2.set_ylabel('Annual Income (k$)')
        ax2.set_title('Age vs Annual Income')
        ax2.legend()
        
        ax3 = fig.add_subplot(223)
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            ax3.scatter(cluster_data['Annual Income (k$)'], cluster_data['Spending Score (1-100)'],
                       c=colors[cluster % len(colors)], label=f'Segment {cluster}',
                       alpha=0.7, s=50)
        ax3.set_xlabel('Annual Income (k$)')
        ax3.set_ylabel('Spending Score')
        ax3.set_title('Annual Income vs Spending Score')
        ax3.legend()
        
        ax4 = fig.add_subplot(224)
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            ax4.scatter(cluster_data['Age'], cluster_data['Spending Score (1-100)'],
                       c=colors[cluster % len(colors)], label=f'Segment {cluster}',
                       alpha=0.7, s=50)
        ax4.set_xlabel('Age')
        ax4.set_ylabel('Spending Score')
        ax4.set_title('Age vs Spending Score')
        ax4.legend()
        
        plt.tight_layout()
        plt.savefig('customer_segments.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Segment comparison bar charts
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Segment Characteristics Comparison', fontsize=16)
        
        # Average Age by segment
        avg_age = self.data.groupby('Cluster')['Age'].mean()
        axes[0, 0].bar(avg_age.index, avg_age.values, color=colors[:len(avg_age)])
        axes[0, 0].set_title('Average Age by Segment')
        axes[0, 0].set_xlabel('Segment')
        axes[0, 0].set_ylabel('Average Age')
        
        # Average Annual Income by segment
        avg_income = self.data.groupby('Cluster')['Annual Income (k$)'].mean()
        axes[0, 1].bar(avg_income.index, avg_income.values, color=colors[:len(avg_income)])
        axes[0, 1].set_title('Average Annual Income by Segment')
        axes[0, 1].set_xlabel('Segment')
        axes[0, 1].set_ylabel('Average Annual Income (k$)')
        
        # Average Spending Score by segment
        avg_spending = self.data.groupby('Cluster')['Spending Score (1-100)'].mean()
        axes[1, 0].bar(avg_spending.index, avg_spending.values, color=colors[:len(avg_spending)])
        axes[1, 0].set_title('Average Spending Score by Segment')
        axes[1, 0].set_xlabel('Segment')
        axes[1, 0].set_ylabel('Average Spending Score')
        
        # Segment sizes
        segment_sizes = self.data['Cluster'].value_counts().sort_index()
        axes[1, 1].pie(segment_sizes.values, labels=[f'Segment {i}' for i in segment_sizes.index], 
                      autopct='%1.1f%%', startangle=90)
        axes[1, 1].set_title('Segment Distribution')
        
        plt.tight_layout()
        plt.savefig('segment_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_recommendations(self):
        """Generate business recommendations based on segment analysis"""
        print(f"\n=== BUSINESS RECOMMENDATIONS ===")
        
        segment_characteristics = {}
        for cluster in sorted(self.data['Cluster'].unique()):
            cluster_data = self.data[self.data['Cluster'] == cluster]
            segment_characteristics[cluster] = {
                'size': len(cluster_data),
                'avg_age': cluster_data['Age'].mean(),
                'avg_income': cluster_data['Annual Income (k$)'].mean(),
                'avg_spending': cluster_data['Spending Score (1-100)'].mean(),
                'gender_dist': cluster_data['Gender'].value_counts().to_dict()
            }
        
        print("Segment-based Marketing Recommendations:")
        print("=" * 50)
        
        for segment, chars in segment_characteristics.items():
            print(f"\nSegment {segment} ({chars['size']} customers):")
            print(f"  Profile: Age {chars['avg_age']:.1f} years, Income ${chars['avg_income']:.1f}k, Spending Score {chars['avg_spending']:.1f}")
            
            # Generate recommendations based on characteristics
            if chars['avg_spending'] > 70:
                print("  → High-value customers - Focus on premium products and VIP services")
            elif chars['avg_spending'] > 50:
                print("  → Medium-value customers - Offer loyalty programs and targeted promotions")
            else:
                print("  → Low-value customers - Focus on entry-level products and basic engagement")
            
            if chars['avg_income'] > 50:
                print("  → High-income segment - Premium pricing and luxury offerings")
            elif chars['avg_income'] > 30:
                print("  → Middle-income segment - Balanced pricing and value propositions")
            else:
                print("  → Lower-income segment - Budget-friendly options and discounts")
            
            if chars['avg_age'] < 30:
                print("  → Young demographic - Digital marketing, social media, trendy products")
            elif chars['avg_age'] < 50:
                print("  → Middle-aged demographic - Family-oriented products, convenience")
            else:
                print("  → Senior demographic - Traditional marketing, accessibility focus")
    
    def save_results(self, output_file='customer_segments_results.csv'):
        """Save the segmentation results to a CSV file"""
        print(f"\n=== SAVING RESULTS ===")
        
        # Save the data with cluster assignments
        self.data.to_csv(output_file, index=False)
        print(f"Results saved to: {output_file}")
        
        # Save segment summary
        segment_summary = self.data.groupby('Cluster').agg({
            'Age': ['mean', 'std'],
            'Annual Income (k$)': ['mean', 'std'],
            'Spending Score (1-100)': ['mean', 'std'],
            'Gender': 'count'
        }).round(2)
        
        segment_summary.to_csv('segment_summary.csv')
        print("Segment summary saved to: segment_summary.csv")
    
    def run_complete_analysis(self, n_clusters=None):
        """
        Run the complete customer segmentation analysis
        
        Args:
            n_clusters (int): Number of clusters. If None, finds optimal k automatically
        """
        print("=== CUSTOMER SEGMENTATION ANALYSIS ===")
        print("=" * 50)
        
        # Step 1: Load data
        if not self.load_data():
            return
        
        # Step 2: Explore data
        self.explore_data()
        
        # Step 3: Preprocess data
        self.preprocess_data()
        
        # Step 4: Find optimal k (if not specified)
        if n_clusters is None:
            self.find_optimal_k()
        
        # Step 5: Perform clustering
        self.perform_clustering(n_clusters)
        
        # Step 6: Analyze segments
        self.analyze_segments()
        
        # Step 7: Visualize segments
        self.visualize_segments()
        
        # Step 8: Generate recommendations
        self.generate_recommendations()
        
        # Step 9: Save results
        self.save_results()
        
        print("\n=== ANALYSIS COMPLETED SUCCESSFULLY ===")
        print("Check the generated PNG files for visualizations and CSV files for results.")


def main():
    """Main function to run the customer segmentation analysis"""
    # Initialize the segmentation analysis
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Run the complete analysis
    # You can specify a custom number of clusters, e.g., segmentation.run_complete_analysis(n_clusters=5)
    segmentation.run_complete_analysis()


if __name__ == "__main__":
    main() 