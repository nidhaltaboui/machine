# AI Coding Instructions for ML Prediction Web App

## Architecture Overview
This is a Flask web application that serves XGBoost ML models for diabetes/heart disease risk prediction. The app loads pre-trained models from pickle files, processes web form data, makes predictions locally, and stores results in SQLite.

Key components:
- `app.py`: Main Flask app with prediction routes, database operations, and model loading
- `train_model.py`: One-time model training script that saves XGBoost models to `xgboost_model.pkl`
- `templates/`: Jinja2 HTML templates for web interface
- `predictions.db`: SQLite database for prediction history and analytics

## Critical Workflows
1. **Model Training**: Run `python train_model.py` once to generate `xgboost_model.pkl` with optimized XGBoost parameters
2. **App Startup**: Execute `python app.py` to start Flask server on port 5001 (not default 5000)
3. **Prediction Flow**: Web forms → data validation → local model prediction → SQLite storage → result display

## Project-Specific Patterns
- **Model Persistence**: Models saved as dict with keys `{'model', 'feature_names', 'accuracy', 'auc'}` in pickle format
- **Data Encoding**: Categorical variables encoded with sklearn LabelEncoder during both training and prediction
- **Database Schema**: Predictions table with 25+ columns matching BRFSS dataset features (see `init_database()`)
- **Dual Models**: Routes `/models2` (diabetes) and `/models3` (heart) share same model file but use different input schemas
- **Error Handling**: Model loading failures redirect to `error.html` with specific error messages
- **French UI**: All user-facing text in French, but code comments/documentation in French

## Integration Points
- **Dependencies**: Core ML stack (pandas, sklearn, xgboost) + Flask + SQLite3
- **Data Source**: `prediction.csv` must exist for training; contains BRFSS health survey data
- **External APIs**: None - all predictions are local for performance
- **Cross-Component**: Model feature order must match training (see `input_df[feature_names]` in prediction routes)

## Code Examples
- **Model Loading**: `MODEL_DATA = load_model()` at app startup, checks for `xgboost_model.pkl`
- **Prediction Input**: Form data converted to dict, then to pandas DataFrame with proper column ordering
- **Database Queries**: Complex analytics in `get_advanced_statistics()` with SQL joins and aggregations
- **Template Rendering**: Results passed as `prediction` dict to `result.html` or `result_heart.html`

Focus on maintaining data consistency between training features and prediction inputs. Always run `train_model.py` before deploying changes to model logic.