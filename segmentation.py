"""
Customer Segmentation - Clustering & Analysis
Unique feature: Combine CLV predictions with customer behavior clustering
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import pickle

class CustomerSegmentation:
    def __init__(self, n_clusters=4):
        self.n_clusters = n_clusters
        self.kmeans = None
        self.scaler = StandardScaler()
        self.segment_names = ['Low-Value', 'Regular', 'High-Value', 'VIP']
        
    def fit(self, df):
        """Train segmentation model"""
        print("🔄 Training Customer Segments...")
        
        # Select clustering features
        feature_cols = ['tenure_months', 'avg_transaction_value', 'transaction_frequency',
                       'email_engagement', 'website_visits', 'total_spent']
        
        X = df[feature_cols].fillna(df[feature_cols].median())
        X_scaled = self.scaler.fit_transform(X)
        
        # Train K-Means
        self.kmeans = KMeans(n_clusters=self.n_clusters, random_state=42, n_init=10)
        clusters = self.kmeans.fit_predict(X_scaled)
        
        # Calculate silhouette score (quality metric)
        silhouette = silhouette_score(X_scaled, clusters)
        print(f"  📊 Silhouette Score: {silhouette:.4f}")
        
        return clusters
    
    def predict_segments(self, df):
        """Assign customers to segments"""
        feature_cols = ['tenure_months', 'avg_transaction_value', 'transaction_frequency',
                       'email_engagement', 'website_visits', 'total_spent']
        
        X = df[feature_cols].fillna(df[feature_cols].median())
        X_scaled = self.scaler.transform(X)
        
        clusters = self.kmeans.predict(X_scaled)
        
        # Map to segment names
        segment_labels = [self.segment_names[c] for c in clusters]
        
        return segment_labels
    
    def get_segment_metrics(self, df, segments):
        """Calculate metrics per segment"""
        df = df.copy()
        df['segment_pred'] = segments
        
        metrics = df.groupby('segment_pred').agg({
            'customer_lifetime_value': ['mean', 'median', 'count'],
            'tenure_months': 'mean',
            'churn_probability': 'mean',
            'email_engagement': 'mean',
            'transaction_frequency': 'mean'
        }).round(2)
        
        return metrics
    
    def save(self, filepath='models/segmentation_model.pkl'):
        """Save segmentation model"""
        import os
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, 'wb') as f:
            pickle.dump({
                'kmeans': self.kmeans,
                'scaler': self.scaler,
                'segment_names': self.segment_names
            }, f)
        print(f"✅ Segmentation model saved: {filepath}")
    
    def load(self, filepath='models/segmentation_model.pkl'):
        """Load segmentation model"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.kmeans = data['kmeans']
            self.scaler = data['scaler']
            self.segment_names = data['segment_names']
        print(f"✅ Segmentation model loaded: {filepath}")

def get_retention_strategies(segment, clv, churn_prob):
    """Generate retention strategies based on segment and churn risk"""
    
    strategies = {
        'Low-Value': {
            'low_churn': 'Monitor for engagement; consider budget-friendly offers',
            'high_churn': 'At risk of leaving - Send personalized re-engagement campaign'
        },
        'Regular': {
            'low_churn': 'Upsell opportunities - Recommend premium products',
            'high_churn': 'Risk of churn - Offer loyalty rewards'
        },
        'High-Value': {
            'low_churn': 'Maintain relationship - VIP benefits program',
            'high_churn': 'Critical retention - Direct outreach from management'
        },
        'VIP': {
            'low_churn': 'Premium service - Dedicated account manager',
            'high_churn': 'Urgent intervention needed - Executive meeting'
        }
    }
    
    churn_status = 'high_churn' if churn_prob > 0.5 else 'low_churn'
    return strategies.get(segment, {}).get(churn_status, 'Standard engagement strategy')

if __name__ == '__main__':
    from data_generation import generate_customer_data
    
    df = generate_customer_data(1000)
    
    segmentation = CustomerSegmentation(n_clusters=4)
    clusters = segmentation.fit(df)
    segments = segmentation.predict_segments(df)
    
    print("\n📊 Segment Distribution:")
    print(pd.Series(segments).value_counts())
    
    segmentation.save()
