"""
Generate synthetic customer data for CLV prediction
Realistic data with patterns for CLV correlation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random

def generate_customer_data(n_customers=1000):
    """Generate realistic synthetic customer data"""
    
    np.random.seed(42)
    random.seed(42)
    
    data = {
        'customer_id': [f'CUST{str(i).zfill(5)}' for i in range(1, n_customers + 1)],
        'age': np.random.randint(18, 75, n_customers),
        'tenure_months': np.random.randint(1, 120, n_customers),
        'avg_transaction_value': np.random.lognormal(3.5, 1, n_customers),
        'transaction_frequency': np.random.randint(1, 50, n_customers),
        'product_diversity': np.random.randint(1, 10, n_customers),
        'support_tickets': np.random.randint(0, 20, n_customers),
        'email_engagement': np.random.uniform(0, 1, n_customers),
        'website_visits': np.random.randint(0, 200, n_customers),
        'last_purchase_days_ago': np.random.randint(1, 365, n_customers),
        'total_spent': np.random.lognormal(4.5, 1.2, n_customers),
        'region': np.random.choice(['North', 'South', 'East', 'West', 'Central'], n_customers),
        'segment': np.random.choice(['New', 'Regular', 'VIP', 'At-Risk'], n_customers),
    }
    
    df = pd.DataFrame(data)
    
    # Create realistic CLV (target variable) with patterns
    # CLV influenced by: tenure, transaction value, frequency, engagement, recency
    clv = (
        df['tenure_months'] * 50 +
        df['avg_transaction_value'] * 10 +
        df['transaction_frequency'] * 25 +
        df['email_engagement'] * 500 +
        df['website_visits'] * 5 +
        (365 - df['last_purchase_days_ago']) * 10 +
        np.random.normal(0, 200, n_customers)
    )
    
    # Adjust by segment
    segment_multipliers = {'New': 0.5, 'Regular': 1.0, 'VIP': 2.5, 'At-Risk': 0.3}
    df['customer_lifetime_value'] = clv * df['segment'].map(segment_multipliers)
    df['customer_lifetime_value'] = df['customer_lifetime_value'].clip(lower=0)
    
    # Add churn probability (related to CLV)
    df['churn_probability'] = 1 / (1 + np.exp((df['customer_lifetime_value'] - 2000) / 1000))
    df['churn_probability'] += (df['last_purchase_days_ago'] / 365) * 0.3
    df['churn_probability'] = df['churn_probability'].clip(0, 1)
    
    return df

def save_sample_data(filepath='sample_customers.csv'):
    """Generate and save sample data"""
    df = generate_customer_data(1000)
    df.to_csv(filepath, index=False)
    print(f"✅ Sample data saved: {filepath}")
    print(f"📊 Dataset: {len(df)} customers, {len(df.columns)} features")
    print(f"💰 CLV Range: ${df['customer_lifetime_value'].min():.2f} - ${df['customer_lifetime_value'].max():.2f}")
    return df

if __name__ == '__main__':
    df = save_sample_data()
    print("\n📈 Dataset Preview:")
    print(df.head())
