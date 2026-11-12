# ML GUI for Recycled Aggregate Bricks Compressive Strength Prediction

This GUI application trains a machine learning model on your CSV data and provides an interactive interface for predicting Compressive Strength (CS) of recycled aggregate bricks.

## Features

- **ML Model Training**: Uses GradientBoostingRegressor (configurable)
- **Interactive GUI**: Input form for CA, RA, Density, Curing, Absorption
- **Real-time Predictions**: Auto-predicts as you adjust inputs
- **Model Metrics**: Displays R², MAE, RMSE for train/test sets
- **Optional Web Dashboard**: Flask server for remote viewing

## Data Format

Your `data.csv` should have columns:
- CA (%)
- RA (%)
- Density (kg/m³)
- Curing (days)
- Absorption (%)
- CS (Compressive Strength, target variable)

## Quick Start

1. **Install Dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```

2. **Run the GUI**:
   - Double-click `run.bat`
   - Or run: `python ml_gui.py`

3. **Use the Interface**:
   - Adjust the input sliders for CA, RA, Density, Curing, Absorption
   - View the predicted CS in real-time
   - Check model metrics in the right panel

## Configuration

Edit `config.py` to:
- Change model type (GradientBoostingRegressor, RandomForestRegressor, SVR)
- Adjust hyperparameters
- Modify input ranges
- Customize GUI theme

## Files

- `ml_gui.py`: Main application
- `config.py`: Configuration settings
- `data.csv`: Training data
- `requirements.txt`: Python dependencies
- `run.bat`: Windows launcher script