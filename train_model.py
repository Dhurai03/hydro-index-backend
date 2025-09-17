import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import pickle

class WaterSafetyPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        self.hmpi_metals = ['arsenic', 'lead', 'cadmium', 'chromium', 'mercury', 'nickel', 'copper']
    
    def generate_sample_data(self):
        """Generate sample training data"""
        np.random.seed(42)
        n_samples = 500
        
        # Low pollution samples
        low_data = np.random.uniform(low=0.1, high=0.5, size=(n_samples, 7))
        low_labels = ['Safe'] * n_samples
        
        # Moderate pollution samples
        mod_data = np.random.uniform(low=0.5, high=2.0, size=(n_samples, 7))
        mod_labels = ['Moderate'] * n_samples
        
        # High pollution samples
        high_data = np.random.uniform(low=2.0, high=10.0, size=(n_samples, 7))
        high_labels = ['Critical'] * n_samples
        
        X = np.vstack([low_data, mod_data, high_data])
        y = np.concatenate([low_labels, mod_labels, high_labels])
        
        return X, y
    
    def train_model(self):
        """Train and save the model"""
        X, y = self.generate_sample_data()
        
        # Encode labels and scale features
        y_encoded = self.label_encoder.fit_transform(y)
        X_scaled = self.scaler.fit_transform(X)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y_encoded, test_size=0.2, random_state=42
        )
        
        # Train XGBoost model
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=3,
            random_state=42,
            n_estimators=100,
            learning_rate=0.1
        )
        
        self.model.fit(X_train, y_train)
        
        # Save model
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }
        
        with open('water_quality_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)
        
        print("Model trained and saved successfully!")

if __name__ == "__main__":
    predictor = WaterSafetyPredictor()
    predictor.train_model()