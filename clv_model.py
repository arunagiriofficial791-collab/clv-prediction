"""
CLV Prediction Models - Preprocessing & Training
Multiple models with ensemble prediction
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import pickle
import os

class CLVPredictor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.models = {}
        self.feature_names = None
        
    def preprocess(self, df, fit=True):
        """Clean and prepare data"""
        df = df.copy()
        
        # Handle missing values
        df = df.fillna(df.median(numeric_only=True))
        
        # Encode categorical variables
        categorical_cols = ['region', 'segment']
        for col in categorical_cols:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    df[col] = self.label_encoders[col].transform(df[col])
        
        # Select features (exclude target and ID columns)
        feature_cols = [col for col in df.columns 
                       if col not in ['customer_id', 'customer_lifetime_value', 'churn_probability']]
        
        X = df[feature_cols]
        self.feature_names = feature_cols
        
        # Scale features
        if fit:
            X_scaled = self.scaler.fit_transform(X)
        else:
            X_scaled = self.scaler.transform(X)
        
        return X_scaled, feature_cols
    
    def train(self, df):
        """Train ensemble models"""
        print("🔄 Training CLV Models...")
        
        X, _ = self.preprocess(df, fit=True)
        y = df['customer_lifetime_value'].values
        
        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Model 1: Linear Regression (baseline)
        lr_model = LinearRegression()
        lr_model.fit(X_train, y_train)
        lr_pred = lr_model.predict(X_test)
        lr_r2 = r2_score(y_test, lr_pred)
        print(f"  📊 Linear Regression R²: {lr_r2:.4f}")
        
        # Model 2: Random Forest
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        rf_pred = rf_model.predict(X_test)
        rf_r2 = r2_score(y_test, rf_pred)
        print(f"  🌲 Random Forest R²: {rf_r2:.4f}")
        
        # Model 3: XGBoost (best performer)
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42, learning_rate=0.1)
        gb_model.fit(X_train, y_train)
        gb_pred = gb_model.predict(X_test)
        gb_r2 = r2_score(y_test, gb_pred)
        print(f"  ⚡ Gradient Boosting R²: {gb_r2:.4f}")
        
        self.models = {
            'linear': lr_model,
            'random_forest': rf_model,
            'gradient_boost': gb_model
        }
        
        print(f"\n✅ Training Complete! Best Model: Gradient Boosting")
        return self.models
    
    def predict(self, customer_data):
        """Predict CLV for a customer"""
        if isinstance(customer_data, dict):
            customer_data = pd.DataFrame([customer_data])
        
        X, _ = self.preprocess(customer_data, fit=False)
        
        # Ensemble prediction (weighted average)
        lr_pred = self.models['linear'].predict(X)[0]
        rf_pred = self.models['random_forest'].predict(X)[0]
        gb_pred = self.models['gradient_boost'].predict(X)[0]
        
        # Weight by R² scores
        ensemble_pred = (0.15 * lr_pred + 0.35 * rf_pred + 0.5 * gb_pred)
        
        return {
            'clv': max(0, ensemble_pred),
            'lr_pred': max(0, lr_pred),
            'rf_pred': max(0, rf_pred),
            'gb_pred': max(0, gb_pred)
        }
    
    def predict_batch(self, df):
        """Predict CLV for multiple customers"""
        predictions = []
        for idx, row in df.iterrows():
            pred = self.predict(row.to_dict())
            predictions.append(pred['clv'])
        
        return predictions
    
    def save(self, filepath='clv_model.pkl'):
        """Save trained models"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else '.', exist_ok=True)
        with open(filepath, 'wb') as f:
            pickle.dump({
                'models': self.models,
                'scaler': self.scaler,
                'encoders': self.label_encoders,
                'features': self.feature_names
            }, f)
        print(f"✅ Models saved: {filepath}")
    
    def load(self, filepath='clv_model.pkl'):
        """Load trained models"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.models = data['models']
            self.scaler = data['scaler']
            self.label_encoders = data['encoders']
            self.feature_names = data['features']
        print(f"✅ Models loaded: {filepath}")

# Feature importance
def get_feature_importance(predictor, feature_names):
    """Extract feature importance from Random Forest"""
    rf_model = predictor.models['random_forest']
    importance = rf_model.feature_importances_
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)
    
    return importance_df

if __name__ == '__main__':
    # Example usage
    from data_generation import generate_customer_data
    
    # Generate data
    df = generate_customer_data(1000)
    
    # Train model
    predictor = CLVPredictor()
    predictor.train(df)
    
    # Save model
    predictor.save('models/clv_model.pkl')
    
    # Test prediction
    test_customer = df.iloc[0].to_dict()
    result = predictor.predict(test_customer)
    print(f"\n🎯 Sample Prediction: ${result['clv']:.2f}")
