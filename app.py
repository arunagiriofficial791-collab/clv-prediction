"""
Flask Web App for CLV Prediction System
Beautiful, interactive dashboard with real-time predictions
"""

from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
from clv_model import CLVPredictor
from segmentation import CustomerSegmentation, get_retention_strategies
from data_generation import generate_customer_data
import os
import json
from io import BytesIO
import csv

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file

# Load models
predictor = CLVPredictor()
segmentation = CustomerSegmentation()

# Initialize demo data if models don't exist
MODELS_PATH = 'models/clv_model.pkl'
SEGMENTS_PATH = 'models/segmentation_model.pkl'

def init_models():
    """Initialize models if they don't exist"""
    global predictor, segmentation
    
    if not os.path.exists(MODELS_PATH) or not os.path.exists(SEGMENTS_PATH):
        print("🔄 Initializing models...")
        df = generate_customer_data(1000)
        
        # Train CLV model
        predictor.train(df)
        predictor.save(MODELS_PATH)
        
        # Train segmentation
        segmentation.fit(df)
        segmentation.save(SEGMENTS_PATH)
    else:
        predictor.load(MODELS_PATH)
        segmentation.load(SEGMENTS_PATH)

# Initialize models on startup
init_models()

@app.route('/')
def dashboard():
    """Main dashboard"""
    return render_template('dashboard.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """Predict CLV for a single customer"""
    try:
        data = request.json
        
        # Ensure all required fields are present
        required_fields = ['age', 'tenure_months', 'avg_transaction_value', 
                          'transaction_frequency', 'product_diversity', 
                          'support_tickets', 'email_engagement', 'website_visits',
                          'last_purchase_days_ago', 'total_spent', 'region', 'segment']
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing field: {field}'}), 400
        
        # Convert to proper types
        customer_data = {
            'age': int(data['age']),
            'tenure_months': int(data['tenure_months']),
            'avg_transaction_value': float(data['avg_transaction_value']),
            'transaction_frequency': int(data['transaction_frequency']),
            'product_diversity': int(data['product_diversity']),
            'support_tickets': int(data['support_tickets']),
            'email_engagement': float(data['email_engagement']),
            'website_visits': int(data['website_visits']),
            'last_purchase_days_ago': int(data['last_purchase_days_ago']),
            'total_spent': float(data['total_spent']),
            'region': data['region'],
            'segment': data['segment']
        }
        
        # Make prediction
        prediction = predictor.predict(customer_data)
        
        # Get segment
        df_temp = pd.DataFrame([customer_data])
        segment = segmentation.predict_segments(df_temp)[0]
        
        # Calculate churn probability (simplified)
        churn_prob = min(1.0, max(0.0, 
            (365 - customer_data['last_purchase_days_ago']) / 365 * 0.3 +
            (1 - customer_data['email_engagement']) * 0.2 +
            customer_data['support_tickets'] / 50 * 0.1
        ))
        
        strategy = get_retention_strategies(segment, prediction['clv'], churn_prob)
        
        return jsonify({
            'success': True,
            'clv': round(prediction['clv'], 2),
            'segment': segment,
            'churn_probability': round(churn_prob, 4),
            'retention_strategy': strategy,
            'model_variants': {
                'linear': round(prediction['lr_pred'], 2),
                'random_forest': round(prediction['rf_pred'], 2),
                'gradient_boost': round(prediction['gb_pred'], 2)
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    """Batch prediction from CSV upload"""
    try:
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        # Read CSV
        df = pd.read_csv(file)
        
        # Make predictions
        predictions = predictor.predict_batch(df)
        segments = segmentation.predict_segments(df)
        
        # Add results to dataframe
        df['predicted_clv'] = predictions
        df['segment'] = segments
        
        # Calculate churn probability
        df['churn_probability'] = np.minimum(1.0, np.maximum(0.0,
            (365 - df['last_purchase_days_ago']) / 365 * 0.3 +
            (1 - df['email_engagement']) * 0.2 +
            df['support_tickets'] / 50 * 0.1
        ))
        
        # Sort by CLV
        df_sorted = df.sort_values('predicted_clv', ascending=False)
        
        # Create response
        top_customers = df_sorted.head(10)[['customer_id', 'predicted_clv', 'segment', 'churn_probability']].to_dict('records')
        
        # Summary statistics
        summary = {
            'total_customers': len(df),
            'avg_clv': round(df['predicted_clv'].mean(), 2),
            'median_clv': round(df['predicted_clv'].median(), 2),
            'total_predicted_value': round(df['predicted_clv'].sum(), 2),
            'high_churn_count': int((df['churn_probability'] > 0.5).sum()),
            'segment_distribution': df['segment'].value_counts().to_dict()
        }
        
        return jsonify({
            'success': True,
            'summary': summary,
            'top_customers': top_customers,
            'download_url': '/api/download-predictions'
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/analytics')
def analytics():
    """Get analytics data"""
    try:
        # Generate sample data for analytics
        df = generate_customer_data(500)
        
        # Segment analysis
        segments = segmentation.predict_segments(df)
        df['segment_pred'] = segments
        
        # Segment distribution
        segment_dist = df['segment_pred'].value_counts().to_dict()
        
        # CLV by region
        clv_by_region = df.groupby('region')['customer_lifetime_value'].mean().to_dict()
        
        # Churn risk distribution
        churn_high = int((df['churn_probability'] > 0.5).sum())
        churn_low = int((df['churn_probability'] <= 0.5).sum())
        
        return jsonify({
            'success': True,
            'segment_distribution': segment_dist,
            'clv_by_region': {k: round(v, 2) for k, v in clv_by_region.items()},
            'churn_distribution': {
                'high_risk': churn_high,
                'low_risk': churn_low
            },
            'avg_clv': round(df['customer_lifetime_value'].mean(), 2),
            'total_predicted_value': round(df['customer_lifetime_value'].sum(), 2)
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/sample-data')
def get_sample_data():
    """Get sample data for demo"""
    try:
        df = generate_customer_data(50)
        data = df.to_dict('records')
        return jsonify({
            'success': True,
            'data': data,
            'count': len(data)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(404)
def not_found(error):
    return render_template('dashboard.html'), 200

if __name__ == '__main__':
    app.run(debug=True, port=5000)
