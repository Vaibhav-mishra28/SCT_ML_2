#!/usr/bin/env python3
"""
Example usage of the Customer Segmentation tool

This script demonstrates different ways to use the customer segmentation
analysis for retail customer data.
"""

from customer_segmentation import CustomerSegmentation
import matplotlib.pyplot as plt

def example_1_basic_analysis():
    """Example 1: Basic analysis with automatic optimal k detection"""
    print("=== EXAMPLE 1: Basic Analysis ===")
    
    # Initialize the segmentation
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Run complete analysis
    segmentation.run_complete_analysis()
    
    print("Basic analysis completed!")

def example_2_custom_clusters():
    """Example 2: Analysis with custom number of clusters"""
    print("\n=== EXAMPLE 2: Custom Number of Clusters ===")
    
    # Initialize the segmentation
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Load and preprocess data
    segmentation.load_data()
    segmentation.preprocess_data()
    
    # Use 5 clusters instead of finding optimal k
    segmentation.perform_clustering(n_clusters=5)
    
    # Analyze and visualize
    segmentation.analyze_segments()
    segmentation.visualize_segments()
    segmentation.generate_recommendations()
    
    # Save with custom filename
    segmentation.save_results('custom_5_clusters_results.csv')
    
    print("Custom clustering analysis completed!")

def example_3_feature_analysis():
    """Example 3: Analysis focusing on specific features"""
    print("\n=== EXAMPLE 3: Feature-Specific Analysis ===")
    
    # Initialize the segmentation
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Load data
    segmentation.load_data()
    
    # Use only Age and Spending Score for clustering
    segmentation.preprocess_data(features=['Age', 'Spending Score (1-100)'])
    
    # Find optimal k
    optimal_k = segmentation.find_optimal_k()
    
    # Perform clustering
    segmentation.perform_clustering(optimal_k)
    
    # Analyze segments
    segmentation.analyze_segments()
    
    print("Feature-specific analysis completed!")

def example_4_segment_comparison():
    """Example 4: Compare different clustering approaches"""
    print("\n=== EXAMPLE 4: Segment Comparison ===")
    
    # Initialize the segmentation
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Load and preprocess data
    segmentation.load_data()
    segmentation.preprocess_data()
    
    # Test different numbers of clusters
    cluster_numbers = [3, 4, 5, 6]
    
    for k in cluster_numbers:
        print(f"\n--- Analysis with {k} clusters ---")
        
        # Perform clustering
        segmentation.perform_clustering(n_clusters=k)
        
        # Get segment statistics
        segment_stats = segmentation.analyze_segments()
        
        # Save results
        segmentation.save_results(f'segments_{k}_clusters.csv')
    
    print("Segment comparison completed!")

def example_5_business_insights():
    """Example 5: Focus on business insights and recommendations"""
    print("\n=== EXAMPLE 5: Business Insights ===")
    
    # Initialize the segmentation
    segmentation = CustomerSegmentation('Mall_Customers.csv')
    
    # Run analysis
    segmentation.load_data()
    segmentation.preprocess_data()
    segmentation.find_optimal_k()
    segmentation.perform_clustering()
    
    # Focus on business insights
    print("\nGenerating detailed business insights...")
    segmentation.generate_recommendations()
    
    # Additional business analysis
    data = segmentation.data
    
    # High-value customers (top 20% spending score)
    high_value_threshold = data['Spending Score (1-100)'].quantile(0.8)
    high_value_customers = data[data['Spending Score (1-100)'] >= high_value_threshold]
    
    print(f"\nHigh-Value Customer Analysis:")
    print(f"Number of high-value customers: {len(high_value_customers)}")
    print(f"Average age of high-value customers: {high_value_customers['Age'].mean():.1f}")
    print(f"Average income of high-value customers: ${high_value_customers['Annual Income (k$)'].mean():.1f}k")
    
    # Gender analysis
    print(f"\nGender Distribution in High-Value Segment:")
    print(high_value_customers['Gender'].value_counts())
    
    print("Business insights analysis completed!")

def main():
    """Run all examples"""
    print("Customer Segmentation Examples")
    print("=" * 50)
    
    try:
        # Run examples
        example_1_basic_analysis()
        example_2_custom_clusters()
        example_3_feature_analysis()
        example_4_segment_comparison()
        example_5_business_insights()
        
        print("\n" + "=" * 50)
        print("All examples completed successfully!")
        print("Check the generated files for results and visualizations.")
        
    except Exception as e:
        print(f"Error running examples: {e}")
        print("Make sure the Mall_Customers.csv file is in the current directory.")

if __name__ == "__main__":
    main() 