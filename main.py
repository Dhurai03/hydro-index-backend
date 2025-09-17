from fastapi import FastAPI, HTTPException, Depends, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from datetime import datetime, timedelta  
import pickle
import io
import warnings
from bson import ObjectId
import motor.motor_asyncio
from PyPDF2 import PdfReader
import json
import re

warnings.filterwarnings('ignore')

# MongoDB setup
MONGODB_URL = "mongodb+srv://voxfix:2005@cluster0.ypja73o.mongodb.net/?retryWrites=true&w=majority&appName=Cluster0"
client = motor.motor_asyncio.AsyncIOMotorClient(MONGODB_URL)
db = client.water_quality
samples_collection = db.samples

app = FastAPI(title="Hydro Index", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class MetalConcentrations(BaseModel):
    arsenic: Optional[float] = 0.0
    lead: Optional[float] = 0.0
    cadmium: Optional[float] = 0.0
    chromium: Optional[float] = 0.0
    mercury: Optional[float] = 0.0
    nickel: Optional[float] = 0.0
    copper: Optional[float] = 0.0

class Location(BaseModel):
    name: Optional[str] = "Unknown"
    latitude: Optional[float] = None
    longitude: Optional[float] = None

class SampleInput(BaseModel):
    location: Location
    concentrations: MetalConcentrations
    unit: Optional[str] = "auto-detect"

class SampleResponse(BaseModel):
    id: str
    timestamp: str
    location: Location
    hmpi_score: float
    pollution_level: str
    recommendation: str
    unit_detected: str
    ml_prediction: str
    ml_confidence: Dict[str, float]
    parameters: Dict[str, Any]

class BatchResponse(BaseModel):
    results: List[SampleResponse]
    summary: Dict[str, Any]

class WaterSafetyPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoder = LabelEncoder()
        
        # Define the heavy metals used for HMPI calculation
        self.hmpi_metals = ['arsenic', 'lead', 'cadmium', 'chromium', 'mercury', 'nickel', 'copper']
        
        # BIS standard limits
        self.standard_limits_ugL = {
            'arsenic': 10.0, 'lead': 10.0, 'cadmium': 3.0, 'chromium': 50.0,
            'mercury': 1.0, 'nickel': 20.0, 'copper': 50.0
        }
        
        self.standard_limits_mgL = {
            'arsenic': 0.01, 'lead': 0.01, 'cadmium': 0.003, 'chromium': 0.05,
            'mercury': 0.001, 'nickel': 0.02, 'copper': 0.05
        }
        
        self.weights_ugL = {metal: 1/limit for metal, limit in self.standard_limits_ugL.items()}
        self.weights_mgL = {metal: 1/limit for metal, limit in self.standard_limits_mgL.items()}
        
        # Load trained model
        self.load_model()

    def load_model(self):
        try:
            with open('water_quality_model.pkl', 'rb') as f:
                model_data = pickle.load(f)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.label_encoder = model_data['label_encoder']
        except FileNotFoundError:
            # Train model if not exists
            self.train_and_save_model()

    def train_and_save_model(self):
        """Train and save the model"""
        np.random.seed(42)
        n_samples = 500
        
        # Generate sample data
        low_data = np.random.uniform(low=0.1, high=0.5, size=(n_samples, 7))
        mod_data = np.random.uniform(low=0.5, high=2.0, size=(n_samples, 7))
        high_data = np.random.uniform(low=2.0, high=10.0, size=(n_samples, 7))
        
        X = np.vstack([low_data, mod_data, high_data])
        y = np.concatenate([['Safe'] * n_samples, ['Moderate'] * n_samples, ['Critical'] * n_samples])
        
        # Encode labels and scale features
        y_encoded = self.label_encoder.fit_transform(y)
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            num_class=3,
            random_state=42,
            n_estimators=100,
            learning_rate=0.1
        )
        self.model.fit(X_scaled, y_encoded)
        
        # Save model
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoder': self.label_encoder
        }
        with open('water_quality_model.pkl', 'wb') as f:
            pickle.dump(model_data, f)

    def detect_unit(self, sample_data):
        """Detect unit of measurement"""
        metal_values = [sample_data.get(metal, 0) for metal in self.hmpi_metals if sample_data.get(metal, 0) > 0]
        if not metal_values:
            return "µg/L"
        median_conc = np.median(metal_values)
        return "mg/L" if median_conc < 1 else "µg/L"

    def calculate_hmpi(self, sample_data, unit_detected):
        """Calculate HMPI score"""
        if unit_detected == "mg/L":
            standard_limits = self.standard_limits_mgL
            weights = self.weights_mgL
        else:
            standard_limits = self.standard_limits_ugL
            weights = self.weights_ugL
        
        numerator = 0
        denominator = 0
        contributions = {}
        
        for metal in self.hmpi_metals:
            if metal in sample_data and sample_data[metal] > 0:
                concentration = sample_data[metal]
                standard = standard_limits[metal]
                weight = weights[metal]
                
                q_i = (concentration / standard) * 100
                numerator += q_i * weight
                denominator += weight
                
                contributions[metal] = {
                    'concentration': concentration,
                    'standard_limit': standard,
                    'q_i': q_i,
                    'weight': weight,
                    'contribution': q_i * weight,
                    'unit': unit_detected
                }
        
        hmpi = numerator / denominator if denominator > 0 else 0
        
        for metal in contributions:
            contributions[metal]['percentage_contribution'] = (
                contributions[metal]['contribution'] / numerator * 100
            ) if numerator > 0 else 0
        
        return hmpi, contributions

    def get_pollution_level(self, hmpi):
        if hmpi < 100:
            return "Safe", "Suitable for drinking"
        elif 100 <= hmpi < 200:
            return "Moderate", "Requires treatment before consumption"
        else:
            return "Critical", "Not suitable for drinking - requires extensive treatment"

    def predict_pollution(self, input_data):
        """ML prediction"""
        input_scaled = self.scaler.transform([input_data])
        prediction_encoded = self.model.predict(input_scaled)
        prediction_proba = self.model.predict_proba(input_scaled)
        prediction = self.label_encoder.inverse_transform(prediction_encoded)
        
        confidence = {
            self.label_encoder.classes_[i]: float(prediction_proba[0][i])
            for i in range(len(self.label_encoder.classes_))
        }
        
        return prediction[0], confidence

# Initialize predictor
predictor = WaterSafetyPredictor()

def normalize_column_name(col_name):
    """Normalize column names to match our expected format"""
    if not isinstance(col_name, str):
        return str(col_name)
    
    col_name = col_name.lower().strip()
    
    # Remove units and special characters
    col_name = re.sub(r'\(.*\)', '', col_name)  # Remove anything in parentheses
    col_name = re.sub(r'[^a-zA-Z]', ' ', col_name)  # Replace non-letters with spaces
    col_name = re.sub(r'\s+', ' ', col_name).strip()  # Collapse multiple spaces
    
    # Map common variations to our standard names
    name_mapping = {
        'arsenic': 'arsenic',
        'lead': 'lead',
        'cadmium': 'cadmium',
        'chromium': 'chromium',
        'mercury': 'mercury',
        'nickel': 'nickel',
        'copper': 'copper',
        'as': 'arsenic',
        'pb': 'lead',
        'cd': 'cadmium',
        'cr': 'chromium',
        'hg': 'mercury',
        'ni': 'nickel',
        'cu': 'copper'
    }
    
    return name_mapping.get(col_name, col_name)

# API endpoints
@app.post("/samples/", response_model=SampleResponse)
async def analyze_sample(sample: SampleInput):
    """Analyze a single water sample"""
    try:
        # Prepare sample data
        sample_data = sample.concentrations.dict()
        location_data = sample.location.dict()
        
        # Detect unit if auto-detect
        unit_detected = sample.unit
        if unit_detected == "auto-detect":
            unit_detected = predictor.detect_unit(sample_data)
        
        # Calculate HMPI
        hmpi, contributions = predictor.calculate_hmpi(sample_data, unit_detected)
        level, recommendation = predictor.get_pollution_level(hmpi)
        
        # ML prediction
        ml_input = [sample_data.get(metal, 0) for metal in predictor.hmpi_metals]
        ml_prediction, ml_confidence = predictor.predict_pollution(ml_input)
        
        # Prepare response
        sample_doc = {
            "timestamp": datetime.now().isoformat(),
            "location": location_data,
            "concentrations": sample_data,
            "hmpi_score": hmpi,
            "pollution_level": level,
            "recommendation": recommendation,
            "unit_detected": unit_detected,
            "ml_prediction": ml_prediction,
            "ml_confidence": ml_confidence,
            "parameters": contributions
        }
        
        # Save to MongoDB
        result = await samples_collection.insert_one(sample_doc)
        sample_doc["id"] = str(result.inserted_id)
        
        return sample_doc
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/samples/batch/", response_model=BatchResponse)
async def analyze_batch_samples(file: UploadFile = File(...)):
    """Process batch file upload"""
    try:
        file_ext = file.filename.split('.')[-1].lower()
        content = await file.read()
        
        if file_ext == 'csv':
            df = pd.read_csv(io.BytesIO(content))
        elif file_ext in ['xlsx', 'xls']:
            df = pd.read_excel(io.BytesIO(content))
        elif file_ext == 'pdf':
            pdf_text = ""
            pdf_reader = PdfReader(io.BytesIO(content))
            for page in pdf_reader.pages:
                pdf_text += page.extract_text()
            
            # Simple PDF parsing - you might need to improve this
            lines = pdf_text.split('\n')
            data = []
            for line in lines:
                if any(char.isdigit() for char in line):
                    values = line.split()
                    numeric_values = [float(v) for v in values if v.replace('.', '').replace('-', '').isdigit()]
                    if len(numeric_values) >= 7:
                        data.append(numeric_values[:7])
            
            if data:
                df = pd.DataFrame(data, columns=predictor.hmpi_metals)
            else:
                # Return empty response if no data extracted
                return BatchResponse(
                    results=[],
                    summary={
                        "total_samples": 0,
                        "average_hmpi": 0,
                        "safe_samples": 0,
                        "moderate_samples": 0,
                        "critical_samples": 0
                    }
                )
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format")
        
        # Normalize column names
        df.columns = [normalize_column_name(col) for col in df.columns]
        
        # Process each row
        results = []
        for idx, row in df.iterrows():
            sample_data = {}
            
            # Extract metal concentrations
            for metal in predictor.hmpi_metals:
                if metal in df.columns and not pd.isna(row[metal]):
                    try:
                        sample_data[metal] = float(row[metal])
                    except (ValueError, TypeError):
                        sample_data[metal] = 0.0
                else:
                    sample_data[metal] = 0.0
            
            # Extract location information if available
            location_info = {"name": f"Batch Sample {idx+1}"}
            
            if 'latitude' in df.columns and not pd.isna(row['latitude']):
                try:
                    location_info['latitude'] = float(row['latitude'])
                except (ValueError, TypeError):
                    pass
                    
            if 'longitude' in df.columns and not pd.isna(row['longitude']):
                try:
                    location_info['longitude'] = float(row['longitude'])
                except (ValueError, TypeError):
                    pass
                    
            if 'location' in df.columns and not pd.isna(row['location']):
                try:
                    location_info['name'] = str(row['location'])
                except (ValueError, TypeError):
                    pass
            
            if sample_data:
                unit_detected = predictor.detect_unit(sample_data)
                hmpi, contributions = predictor.calculate_hmpi(sample_data, unit_detected)
                level, recommendation = predictor.get_pollution_level(hmpi)
                
                ml_input = [sample_data.get(metal, 0) for metal in predictor.hmpi_metals]
                ml_prediction, ml_confidence = predictor.predict_pollution(ml_input)
                
                sample_doc = {
                    "timestamp": datetime.now().isoformat(),
                    "location": location_info,
                    "concentrations": sample_data,
                    "hmpi_score": hmpi,
                    "pollution_level": level,
                    "recommendation": recommendation,
                    "unit_detected": unit_detected,
                    "ml_prediction": ml_prediction,
                    "ml_confidence": ml_confidence,
                    "parameters": contributions
                }
                
                result = await samples_collection.insert_one(sample_doc)
                sample_doc["id"] = str(result.inserted_id)
                results.append(sample_doc)
        
        # Summary statistics
        hmpi_scores = [r["hmpi_score"] for r in results]
        pollution_levels = [r["pollution_level"] for r in results]
        
        summary = {
            "total_samples": len(results),
            "average_hmpi": np.mean(hmpi_scores) if hmpi_scores else 0,
            "safe_samples": pollution_levels.count("Safe"),
            "moderate_samples": pollution_levels.count("Moderate"),
            "critical_samples": pollution_levels.count("Critical")
        }
        
        return BatchResponse(results=results, summary=summary)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/samples/", response_model=List[SampleResponse])
async def get_samples(days: int = 30, location: Optional[str] = None):
    """Get historical samples with optional filtering"""
    try:
        # Calculate date filter
        from_date = datetime.now() - timedelta(days=days)
        
        query = {"timestamp": {"$gte": from_date.isoformat()}}
        if location:
            query["location.name"] = {"$regex": location, "$options": "i"}
        
        samples = await samples_collection.find(query).sort("timestamp", -1).to_list(1000)
        
        # Convert ObjectId to string
        for sample in samples:
            sample["id"] = str(sample["_id"])
            del sample["_id"]
        
        return samples
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/samples/{sample_id}", response_model=SampleResponse)
async def get_sample(sample_id: str):
    """Get a specific sample by ID"""
    try:
        sample = await samples_collection.find_one({"_id": ObjectId(sample_id)})
        if not sample:
            raise HTTPException(status_code=404, detail="Sample not found")
        
        sample["id"] = str(sample["_id"])
        del sample["_id"]
        return sample
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.delete("/samples/")
async def delete_samples(
    delete_all: bool = False,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    sample_ids: Optional[List[str]] = None
):
    """Delete samples based on criteria"""
    try:
        query = {}
        
        if delete_all:
            result = await samples_collection.delete_many({})
            return {"message": f"Deleted {result.deleted_count} samples"}
        
        elif start_date and end_date:
            query["timestamp"] = {
                "$gte": start_date,
                "$lette": end_date
            }
            result = await samples_collection.delete_many(query)
            return {"message": f"Deleted {result.deleted_count} samples from {start_date} to {end_date}"}
        
        elif sample_ids:
            object_ids = [ObjectId(id) for id in sample_ids]
            query["_id"] = {"$in": object_ids}
            result = await samples_collection.delete_many(query)
            return {"message": f"Deleted {result.deleted_count} selected samples"}
        
        else:
            raise HTTPException(status_code=400, detail="Invalid delete parameters")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats/")
async def get_statistics(days: int = 30):
    """Get overall statistics"""
    try:
        from_date = datetime.now() - timedelta(days=days)
        
        # Get samples from date range
        samples = await samples_collection.find({
            "timestamp": {"$gte": from_date.isoformat()}
        }).to_list(1000)
        
        if not samples:
            return {
                "total_samples": 0,
                "average_hmpi": 0,
                "safe_samples": 0,
                "moderate_samples": 0,
                "critical_samples": 0
            }
        
        hmpi_scores = [s["hmpi_score"] for s in samples]
        pollution_levels = [s["pollution_level"] for s in samples]
        
        return {
            "total_samples": len(samples),
            "average_hmpi": np.mean(hmpi_scores),
            "safe_samples": pollution_levels.count("Safe"),
            "moderate_samples": pollution_levels.count("Moderate"),
            "critical_samples": pollution_levels.count("Critical")
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)