# Real Estate Valuation & Market Segmentation System

## Cloud-Based Predictive Analytics Challenge
**Position:** Machine Learning Engineer / Data Scientist - Medlaunch Concepts

---

## Overview

This project implements a comprehensive ML system for Florida real estate that:
1. **Segments properties** into market clusters using unsupervised learning
2. **Predicts property values** using supervised models
3. **Identifies undervalued/overvalued properties** for investment opportunities
4. **Deploys models** to cloud endpoints for real-time predictions

## Project Structure

```
HomeSegmentation/
├── homes.csv                        # Raw dataset (7,000+ Florida properties)
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── Notebooks/
│   ├── 01_EDA_and_Features.ipynb    # Part 1: EDA & Feature Engineering (20 pts)
│   ├── 02_Clustering_Analysis.ipynb # Part 2: Market Segmentation (25 pts)
│   ├── 03_Value_Prediction.ipynb    # Part 3: Value Prediction (30 pts)
│   ├── 04_Mispricing_Detection.ipynb# Part 4: Business Application (15 pts)
│   └── 05_Model_Deployment.ipynb    # Part 5: Cloud Deployment (30 pts)
│
├── Deployment Scripts/
│   ├── score.py                     # Azure ML scoring script
│   ├── inference.py                 # SageMaker inference script
│   ├── azure_deploy.py              # Azure ML deployment code
│   ├── sagemaker_deploy.py          # SageMaker deployment code
│   └── app.py                       # Flask API for local testing
│
└── Output/
    ├── homes_processed.csv          # Processed data with engineered features
    ├── homes_clustered.csv          # Data with cluster labels
    ├── homes_with_predictions.csv   # Data with model predictions
    ├── model_comparison.csv         # Model performance comparison
    ├── undervalued_properties.csv   # Top 50 investment opportunities
    └── model/                       # Trained model artifacts
        ├── best_model.pkl
        ├── scaler.pkl
        ├── model_features.pkl
        └── model_metadata.json
```

## Setup Instructions

### 1. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate (macOS/Linux)
source venv/bin/activate

# Activate (Windows)
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Cloud Platform Setup

#### Option A: Azure ML Studio (Recommended)
1. Create free Azure account at portal.azure.com
2. Create ML workspace (free tier: 4 hours compute/month)
3. Upload dataset to workspace storage
4. Run notebooks in Azure ML Studio

#### Option B: AWS SageMaker
1. Create AWS free tier account
2. Open SageMaker Studio
3. Upload dataset to S3 bucket
4. Run notebooks in SageMaker

### 3. Run Notebooks in Order

Execute notebooks sequentially:
1. `01_EDA_and_Features.ipynb` → Generates `homes_processed.csv`
2. `02_Clustering_Analysis.ipynb` → Generates `homes_clustered.csv`
3. `03_Value_Prediction.ipynb` → Trains models, generates `best_model.pkl`
4. `04_Mispricing_Detection.ipynb` → Identifies investment opportunities
5. `05_Model_Deployment.ipynb` → Creates deployment artifacts & deploys

## Notebooks Summary

### Part 1: EDA & Feature Engineering (20 points)
- **Data Quality Assessment**: 6 issues documented (zeros, outliers, invalid dates, inconsistencies, duplicates, suspicious sales)
- **Feature Engineering**: 25+ features including:
  - `PricePerSqFt`, `PropertyAge`, `ValuePerAcre`
  - `BuildingToLandRatio`, `BathToBedroomRatio`
  - Location aggregations (`NeighborhoodMedianValue`, `ZipMedianValue`)
  - Binary indicators (`IsLuxury`, `IsHomestead`, `HasExtraFeatures`)
  - Log transforms and interaction terms
- **Correlation Analysis**: Heatmap with multicollinearity detection
- **Cloud Logging**: MLflow experiment tracking

### Part 2: Market Segmentation (25 points)
- **Algorithms**: K-Means + Gaussian Mixture Models
- **Evaluation Metrics**: Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Index
- **Cluster Range**: 4-8 clusters tested
- **Visualization**: PCA and t-SNE plots
- **Business Labels**: Interpretable segment names (e.g., "Luxury Premium Homes", "Compact Starter Homes")
- **Sample Validation**: 10 properties per cluster reviewed

### Part 3: Value Prediction (30 points)
- **Baseline Models**: Linear Regression, Decision Tree
- **Advanced Models**: 
  - XGBoost/GradientBoosting (ensemble)
  - Ridge Regression (regularized)
  - Random Forest (additional)
- **Hyperparameter Tuning**: RandomizedSearchCV with 15+ configurations logged
- **Target Metrics**: R² ≥ 0.75, MAPE < 15%
- **Analysis**: Residual plots, feature importance, error by property type

### Part 4: Mispricing Detection (15 points)
- **ValueGap Calculation**: `LastSalePrice - PredictedValue`
- **Undervalued Properties**: Top 50 properties sold below predicted value
- **Pattern Discovery**: 
  - Geographic patterns by neighborhood
  - Mispricing by property type
  - Price range analysis
- **Investment Dashboard**: Visual summary of opportunities

### Part 5: Model Deployment (30 points)
- **Model Registration**: Versioned with metadata
- **Scoring Scripts**: Azure ML (`score.py`) and SageMaker (`inference.py`)
- **Deployment Code**: Ready-to-run scripts for both platforms
- **Testing**: 5 sample properties, latency < 2 seconds
- **API Documentation**: Example requests/responses, curl commands
- **Local Testing**: Flask API for validation

## Key Results

### Model Performance (Expected)
| Model | R² Score | RMSE | MAPE |
|-------|----------|------|------|
| XGBoost | ~0.85+ | ~$50K | ~10-12% |
| Random Forest | ~0.83+ | ~$55K | ~11-13% |
| Ridge Regression | ~0.78+ | ~$65K | ~13-15% |

### Market Segments Identified
- **Luxury Premium Homes**: High value/sqft, extra features
- **Large Family Estates**: 2500+ sqft, multiple bedrooms
- **Modern Upscale Properties**: Recent construction, mid-high value
- **Mid-Range Family Homes**: Standard suburban, homestead
- **Compact Starter Homes**: <1500 sqft, affordable

## API Usage

### Request Format
```json
{
  "TotalHeatedAreaSqFt": 2500,
  "Acreage": 0.25,
  "TotalBedrooms": 4,
  "TotalBathrooms": 3,
  "PropertyAge": 15,
  "TotalLandValue": 80000,
  "TotalBuildingValue": 250000
}
```

### Response Format
```json
{
  "predicted_value": 345000.00,
  "confidence_interval_low": 277380.00,
  "confidence_interval_high": 412620.00
}
```

## Submission Checklist

### Required Files
- [x] `01_EDA_and_Features.ipynb`
- [x] `02_Clustering_Analysis.ipynb` (Full Track)
- [x] `03_Value_Prediction.ipynb`
- [x] `04_Mispricing_Detection.ipynb` (Full Track)
- [x] `05_Model_Deployment.ipynb`
- [x] `requirements.txt`
- [x] `model_comparison.csv`
- [x] `undervalued_properties.csv` (Full Track)

### Screenshots Required
- [ ] Cloud workspace overview
- [ ] Experiment tracking dashboard (hyperparameter tuning runs)
- [ ] Deployed model endpoint
- [ ] Sample prediction requests/responses

### Written Report (2 pages max)
- [ ] Key findings from EDA
- [ ] Model performance summary
- [ ] Cloud deployment approach
- [ ] Market segments discovered (Full Track)
- [ ] Top 10 investment opportunities (Full Track)

## Technologies Used

- **ML Frameworks**: scikit-learn, XGBoost, LightGBM
- **Data Processing**: pandas, numpy, scipy
- **Visualization**: matplotlib, seaborn, plotly
- **Cloud MLOps**: Azure ML SDK, AWS SageMaker, MLflow
- **Deployment**: Flask, Docker

## Important Notes

1. **Keep endpoint live** for 5 days after submission for grading
2. **Monitor compute hours** - don't waste on debugging
3. **Use automated hyperparameter tuning** to save time
4. **Test deployment early** - it's harder than expected

---

**Author:** [Your Name]  
**Challenge Duration:** 72 hours  
**Platform:** Azure ML Studio / AWS SageMaker
