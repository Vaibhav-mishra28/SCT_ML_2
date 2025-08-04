#!/usr/bin/env python3
"""
Summary Report for Customer Segmentation Analysis

This script provides a quick summary of the customer segmentation results
and key business insights.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

def generate_summary_report():
    """Generate a comprehensive summary report of the segmentation analysis"""
    
    print("=" * 60)
    print("CUSTOMER SEGMENTATION SUMMARY REPORT")
    print("=" * 60)
    
    # Load the results
    try:
        data = pd.read_csv('customer_segments_results.csv')
        print("✓ Results loaded successfully")
    except FileNotFoundError:
        print("❌ Results file not found. Please run customer_segmentation.py first.")
        return
    
    # Basic dataset info
    print(f"\n📊 DATASET OVERVIEW")
    print(f"Total customers: {len(data)}")
    print(f"Features analyzed: Age, Annual Income, Spending Score")
    print(f"Number of segments: {data['Cluster'].nunique()}")
    
    # Segment overview
    print(f"\n🎯 SEGMENT OVERVIEW")
    segment_counts = data['Cluster'].value_counts().sort_index()
    for segment, count in segment_counts.items():
        percentage = (count / len(data)) * 100
        print(f"Segment {segment}: {count} customers ({percentage:.1f}%)")
    
    # Key insights
    print(f"\n💡 KEY INSIGHTS")
    
    # High-value customers
    high_spending = data[data['Spending Score (1-100)'] >= 70]
    print(f"High-spending customers (Score ≥70): {len(high_spending)} ({len(high_spending)/len(data)*100:.1f}%)")
    
    # High-income customers
    high_income = data[data['Annual Income (k$)'] >= 80]
    print(f"High-income customers (≥$80k): {len(high_income)} ({len(high_income)/len(data)*100:.1f}%)")
    
    # Young customers
    young_customers = data[data['Age'] <= 30]
    print(f"Young customers (≤30 years): {len(young_customers)} ({len(young_customers)/len(data)*100:.1f}%)")
    
    # Segment characteristics
    print(f"\n📈 SEGMENT CHARACTERISTICS")
    segment_stats = data.groupby('Cluster').agg({
        'Age': 'mean',
        'Annual Income (k$)': 'mean',
        'Spending Score (1-100)': 'mean'
    }).round(1)
    
    for segment in segment_stats.index:
        age = segment_stats.loc[segment, 'Age']
        income = segment_stats.loc[segment, 'Annual Income (k$)']
        spending = segment_stats.loc[segment, 'Spending Score (1-100)']
        size = segment_counts[segment]
        
        print(f"\nSegment {segment} ({size} customers):")
        print(f"  • Average Age: {age} years")
        print(f"  • Average Income: ${income}k")
        print(f"  • Average Spending Score: {spending}")
        
        # Segment classification
        if spending > 70:
            spending_class = "High Spenders"
        elif spending > 50:
            spending_class = "Medium Spenders"
        else:
            spending_class = "Low Spenders"
            
        if income > 70:
            income_class = "High Income"
        elif income > 50:
            income_class = "Middle Income"
        else:
            income_class = "Lower Income"
            
        if age < 30:
            age_class = "Young"
        elif age < 50:
            age_class = "Middle-aged"
        else:
            age_class = "Senior"
            
        print(f"  • Classification: {age_class}, {income_class}, {spending_class}")
    
    # Business recommendations
    print(f"\n🎯 BUSINESS RECOMMENDATIONS")
    
    # Find most valuable segment
    segment_value = data.groupby('Cluster').agg({
        'Spending Score (1-100)': 'mean',
        'Annual Income (k$)': 'mean'
    })
    segment_value['Value Score'] = (segment_value['Spending Score (1-100)'] * 0.6 + 
                                   segment_value['Annual Income (k$)'] * 0.4)
    
    most_valuable = segment_value['Value Score'].idxmax()
    print(f"• Most valuable segment: Segment {most_valuable}")
    
    # Find growth potential segment
    young_high_spending = data[(data['Age'] <= 30) & (data['Spending Score (1-100)'] >= 60)]
    if len(young_high_spending) > 0:
        growth_segment = young_high_spending['Cluster'].mode().iloc[0]
        print(f"• High growth potential: Segment {growth_segment} (young high-spenders)")
    
    # Marketing recommendations
    print(f"\n📢 MARKETING STRATEGIES")
    print("• Segment 3: Premium products, VIP services (high income + high spending)")
    print("• Segment 4: Trendy products, social media marketing (young + high spending)")
    print("• Segment 2: Entry-level products, basic engagement (high income + low spending)")
    print("• Segment 5: Budget-friendly options, discounts (low income + low spending)")
    
    # Generate summary visualization
    create_summary_visualization(data)
    
    print(f"\n📁 FILES GENERATED")
    print("• customer_segments_results.csv - Complete results with cluster assignments")
    print("• segment_summary.csv - Statistical summary of segments")
    print("• Multiple PNG files - Visualizations and charts")
    
    print(f"\n" + "=" * 60)
    print("SUMMARY REPORT COMPLETED")
    print("=" * 60)

def create_summary_visualization(data):
    """Create a summary visualization of the segments"""
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('Customer Segmentation Summary', fontsize=16, fontweight='bold')
    
    # Segment sizes
    segment_counts = data['Cluster'].value_counts().sort_index()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
    
    axes[0, 0].pie(segment_counts.values, labels=[f'Segment {i}' for i in segment_counts.index], 
                   autopct='%1.1f%%', colors=colors[:len(segment_counts)], startangle=90)
    axes[0, 0].set_title('Segment Distribution', fontweight='bold')
    
    # Average spending by segment
    avg_spending = data.groupby('Cluster')['Spending Score (1-100)'].mean()
    axes[0, 1].bar(avg_spending.index, avg_spending.values, color=colors[:len(avg_spending)])
    axes[0, 1].set_title('Average Spending Score by Segment', fontweight='bold')
    axes[0, 1].set_xlabel('Segment')
    axes[0, 1].set_ylabel('Average Spending Score')
    
    # Average income by segment
    avg_income = data.groupby('Cluster')['Annual Income (k$)'].mean()
    axes[1, 0].bar(avg_income.index, avg_income.values, color=colors[:len(avg_income)])
    axes[1, 0].set_title('Average Annual Income by Segment', fontweight='bold')
    axes[1, 0].set_xlabel('Segment')
    axes[1, 0].set_ylabel('Average Annual Income (k$)')
    
    # Average age by segment
    avg_age = data.groupby('Cluster')['Age'].mean()
    axes[1, 1].bar(avg_age.index, avg_age.values, color=colors[:len(avg_age)])
    axes[1, 1].set_title('Average Age by Segment', fontweight='bold')
    axes[1, 1].set_xlabel('Segment')
    axes[1, 1].set_ylabel('Average Age')
    
    plt.tight_layout()
    plt.savefig('segmentation_summary.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Summary visualization saved as 'segmentation_summary.png'")

if __name__ == "__main__":
    generate_summary_report() 