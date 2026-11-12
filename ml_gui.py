#!/usr/bin/env python3
"""
ML Model GUI with Tkinter and Optional Flask Web Visualization
Trains an ML model on CSV data and provides an interactive prediction interface.

Features:
  - Parameter input form with validation
  - Configurable ML model and hyperparameters
  - Auto-prediction on input change
  - Live metrics display (R², MAE, etc.)
  - Optional Flask web panel for remote viewing
  - Threading for non-blocking training
  - Error handling and status bar

Author: Generated ML Tool
Date: 2026
"""

import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import pandas as pd
import numpy as np
import threading
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List, Tuple, Dict, Optional, Any
from dataclasses import dataclass

# Import configuration
from config import FEATURE_PARAMETERS, MODEL_CONFIG, TARGET_NAME, THEME, FLASK_ENABLED, FLASK_PORT, FLASK_HOST

# ML imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.svm import SVR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================================
# CONFIGURATION & CONSTANTS
# ============================================================================

@dataclass
class FeatureConfig:
    """Configuration for a single input feature."""
    name: str
    unit: str
    min_val: float
    max_val: float
    
    def display(self) -> str:
        """Return formatted label."""
        return f"{self.name}\n({self.unit})"


# Configuration imported from config.py

# ============================================================================
# DATA & MODEL MANAGEMENT
# ============================================================================

class DataManager:
    """Manages CSV loading, preprocessing, and model training."""
    
    def __init__(self, csv_path: Path, feature_params: List[FeatureConfig]):
        self.csv_path = csv_path
        self.feature_params = feature_params
        self.feature_names = [p.name for p in feature_params]
        self.target_name = TARGET_NAME
        
        self.df: Optional[pd.DataFrame] = None
        self.X_train: Optional[np.ndarray] = None
        self.X_test: Optional[np.ndarray] = None
        self.y_train: Optional[np.ndarray] = None
        self.y_test: Optional[np.ndarray] = None
        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[Any] = None
        
        self.metrics: Dict[str, float] = {}
        self.is_trained = False
        
    def load_csv(self) -> bool:
        """Load and validate CSV file."""
        try:
            self.df = pd.read_csv(self.csv_path)
            
            # Trim whitespace from column names
            self.df.columns = self.df.columns.str.strip()
            
            # Validate required columns
            missing_cols = set(self.feature_names + [self.target_name]) - set(self.df.columns)
            if missing_cols:
                raise ValueError(f"Missing columns: {missing_cols}")
            
            # Check data integrity
            if self.df.empty:
                raise ValueError("CSV file is empty")
            
            print(f"✓ Loaded {len(self.df)} samples from {self.csv_path.name}")
            return True
            
        except Exception as e:
            print(f"✗ Failed to load CSV: {e}")
            return False
    
    def train_model(self, progress_callback=None) -> bool:
        """Train the ML model on thread-safe operation."""
        try:
            if self.df is None:
                raise ValueError("CSV not loaded yet")
            
            if progress_callback:
                progress_callback("Preparing data...")
            
            # Extract features and target
            X = self.df[self.feature_names].values.astype(np.float32)
            y = self.df[self.target_name].values.astype(np.float32)
            
            # Train/test split
            test_size = MODEL_CONFIG["test_split"]
            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X, y, test_size=test_size, random_state=42
            )
            
            # Standardize features
            self.scaler = StandardScaler()
            self.X_train = self.scaler.fit_transform(self.X_train)
            self.X_test = self.scaler.transform(self.X_test)
            
            if progress_callback:
                progress_callback("Training model...")
            
            # Initialize model
            model_type = MODEL_CONFIG["type"]
            hyperparams = MODEL_CONFIG["hyperparameters"]
            
            if model_type == "GradientBoostingRegressor":
                self.model = GradientBoostingRegressor(**hyperparams)
            elif model_type == "RandomForestRegressor":
                self.model = RandomForestRegressor(**hyperparams)
            elif model_type == "SVR":
                self.model = SVR(**{k: v for k, v in hyperparams.items() 
                                     if k in ['kernel', 'C', 'gamma', 'epsilon']})
            else:
                raise ValueError(f"Unknown model type: {model_type}")
            
            # Train
            self.model.fit(self.X_train, self.y_train)
            
            # Evaluate
            if progress_callback:
                progress_callback("Computing metrics...")
            
            y_pred_train = self.model.predict(self.X_train)
            y_pred_test = self.model.predict(self.X_test)
            
            self.metrics = {
                "r2_train": r2_score(self.y_train, y_pred_train),
                "r2_test": r2_score(self.y_test, y_pred_test),
                "mae_train": mean_absolute_error(self.y_train, y_pred_train),
                "mae_test": mean_absolute_error(self.y_test, y_pred_test),
                "rmse_train": np.sqrt(mean_squared_error(self.y_train, y_pred_train)),
                "rmse_test": np.sqrt(mean_squared_error(self.y_test, y_pred_test)),
            }
            
            self.is_trained = True
            print(f"✓ Model trained successfully")
            print(f"  R² (test): {self.metrics['r2_test']:.4f}")
            print(f"  MAE (test): {self.metrics['mae_test']:.2f}")
            return True
            
        except Exception as e:
            print(f"✗ Training failed: {e}")
            return False
    
    def predict(self, values: Dict[str, float]) -> Optional[float]:
        """Predict for given feature values."""
        if not self.is_trained or self.model is None or self.scaler is None:
            return None
        
        try:
            # Extract in correct order
            X = np.array([[values.get(name, 0.0) for name in self.feature_names]], 
                         dtype=np.float32)
            X_scaled = self.scaler.transform(X)
            return float(self.model.predict(X_scaled)[0])
        except Exception as e:
            print(f"Prediction error: {e}")
            return None


# ============================================================================
# FLASK WEB SERVER (Optional)
# ============================================================================

def create_flask_app(data_manager: DataManager):
    """Create Flask app for web visualization (optional)."""
    try:
        from flask import Flask, jsonify, render_template_string
        
        app = Flask(__name__)
        
        @app.route("/api/metrics")
        def get_metrics():
            """Return model metrics as JSON."""
            return jsonify({
                "trained": data_manager.is_trained,
                "metrics": data_manager.metrics,
                "last_update": datetime.now().isoformat(),
            })
        
        @app.route("/api/predict", methods=["POST"])
        def api_predict():
            """Predict via API."""
            from flask import request
            values = request.json
            prediction = data_manager.predict(values)
            return jsonify({"prediction": prediction})
        
        @app.route("/")
        def dashboard():
            """Simple HTML dashboard."""
            html = """
            <!DOCTYPE html>
            <html>
            <head>
                <title>ML Model Dashboard</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }
                    .container { max-width: 900px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }
                    h1 { color: #333; }
                    .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; margin: 20px 0; }
                    .metric-card { background: #f9f9f9; padding: 15px; border-left: 4px solid #3498db; border-radius: 4px; }
                    .metric-label { font-size: 12px; color: #666; font-weight: bold; }
                    .metric-value { font-size: 24px; color: #2c3e50; font-weight: bold; }
                    .status { padding: 10px; border-radius: 4px; margin: 10px 0; }
                    .status.ready { background: #d4edda; color: #155724; }
                    .status.training { background: #fff3cd; color: #856404; }
                </style>
            </head>
            <body>
                <div class="container">
                    <h1>📊 ML Model Dashboard</h1>
                    <div id="status" class="status training">Loading metrics...</div>
                    <div class="metrics" id="metrics">
                        <div class="metric-card">
                            <div class="metric-label">R² (Test)</div>
                            <div class="metric-value" id="r2">--</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">MAE (Test)</div>
                            <div class="metric-value" id="mae">--</div>
                        </div>
                        <div class="metric-card">
                            <div class="metric-label">RMSE (Test)</div>
                            <div class="metric-value" id="rmse">--</div>
                        </div>
                    </div>
                    <p style="text-align: center; color: #999; font-size: 12px;">
                        Auto-refreshing... Last update: <span id="timestamp">--</span>
                    </p>
                </div>
                <script>
                    function updateMetrics() {
                        fetch('/api/metrics')
                            .then(r => r.json())
                            .then(data => {
                                if (data.trained) {
                                    document.getElementById('r2').textContent = 
                                        data.metrics.r2_test.toFixed(4);
                                    document.getElementById('mae').textContent = 
                                        data.metrics.mae_test.toFixed(2);
                                    document.getElementById('rmse').textContent = 
                                        data.metrics.rmse_test.toFixed(2);
                                    document.getElementById('status').className = 'status ready';
                                    document.getElementById('status').textContent = '✓ Model Ready';
                                } else {
                                    document.getElementById('status').textContent = '⏳ Training...';
                                }
                                document.getElementById('timestamp').textContent = 
                                    new Date(data.last_update).toLocaleTimeString();
                            })
                            .catch(e => console.error('Fetch error:', e));
                    }
                    updateMetrics();
                    setInterval(updateMetrics, 2000);
                </script>
            </body>
            </html>
            """
            return render_template_string(html)
        
        return app
        
    except ImportError:
        print("Flask not installed; web dashboard disabled")
        return None


# ============================================================================
# TKINTER GUI
# ============================================================================

class MLGUI:
    """Main Tkinter GUI application."""
    
    def __init__(self, root: tk.Tk, data_manager: DataManager):
        self.root = root
        self.dm = data_manager
        self.flask_app = None
        self.flask_thread = None
        
        # GUI state
        self.input_vars: Dict[str, tk.DoubleVar] = {}
        self.input_entries: Dict[str, tk.Entry] = {}
        self.prediction_var = tk.StringVar(value="--")
        self.status_var = tk.StringVar(value="Ready")
        self.metrics_var = tk.StringVar(value="")
        
        self._setup_ui()
        self._load_and_train()
    
    def _setup_ui(self):
        """Build the GUI layout."""
        self.root.title("ML Model Predictor")
        self.root.geometry("1000x700")
        self.root.resizable(True, True)
        
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main container
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.grid(row=0, column=0, sticky="nsew")
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        main_frame.columnconfigure(1, weight=1)
        main_frame.rowconfigure(1, weight=1)
        
        # ---- LEFT: Input Form ----
        left_frame = ttk.LabelFrame(main_frame, text="📋 Input Features", padding="10")
        left_frame.grid(row=0, column=0, rowspan=2, sticky="nsew", padx=(0, 5))
        left_frame.columnconfigure(1, weight=1)
        
        # Create input fields (2-column layout)
        for idx, param in enumerate(self.dm.feature_params):
            row = idx // 2
            col = idx % 2
            
            # Label
            label = ttk.Label(left_frame, text=param.display(), justify="center")
            label.grid(row=row*2, column=col, sticky="ew", padx=5, pady=(10, 0))
            
            # Var and entry
            var = tk.DoubleVar(value=(param.min_val + param.max_val) / 2)
            self.input_vars[param.name] = var
            
            entry = ttk.Entry(left_frame, textvariable=var, width=10)
            entry.grid(row=row*2+1, column=col, sticky="ew", padx=5, pady=(0, 10))
            self.input_entries[param.name] = entry
            
            # Bind on-change (will trigger auto-predict)
            var.trace_add("write", self._on_input_change)
        
        # Buttons frame
        button_frame = ttk.Frame(left_frame)
        button_frame.grid(row=len(self.dm.feature_params), column=0, columnspan=2, sticky="ew", pady=10)
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)
        
        ttk.Button(button_frame, text="📌 Example Values", 
                  command=self._load_example_values).grid(row=0, column=0, sticky="ew", padx=2)
        ttk.Button(button_frame, text="🔄 Reset", 
                  command=self._reset_inputs).grid(row=0, column=1, sticky="ew", padx=2)
        
        # ---- RIGHT: Prediction & Metrics ----
        right_frame = ttk.LabelFrame(main_frame, text="🎯 Prediction & Metrics", padding="10")
        right_frame.grid(row=0, column=1, sticky="nsew", padx=(5, 0))
        right_frame.columnconfigure(0, weight=1)
        
        # Prediction display
        pred_label = ttk.Label(right_frame, text="Predicted Value:")
        pred_label.pack(anchor="w", pady=(0, 5))
        
        pred_display = ttk.Label(
            right_frame, 
            textvariable=self.prediction_var,
            font=(THEME["font_family"], 20, "bold"),
            foreground=THEME["success"]
        )
        pred_display.pack(anchor="center", pady=(0, 15))
        
        # Metrics display
        metrics_label = ttk.Label(right_frame, text="Model Metrics:")
        metrics_label.pack(anchor="w", pady=(10, 5))
        
        metrics_text = tk.Text(right_frame, height=12, width=40, state="disabled")
        metrics_text.pack(fill="both", expand=True, pady=(0, 10))
        self.metrics_display = metrics_text
        
        # ---- BOTTOM: Status Bar ----
        status_frame = ttk.Frame(main_frame)
        status_frame.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(5, 0))
        status_frame.columnconfigure(0, weight=1)
        
        status_label = ttk.Label(status_frame, textvariable=self.status_var)
        status_label.pack(anchor="w", side="left")
        
        web_button = ttk.Button(status_frame, text="🌐 Open Web Dashboard", 
                               command=self._open_web_dashboard)
        web_button.pack(anchor="e", side="right", padx=(5, 0))
        
        # Separator
        ttk.Separator(main_frame, orient="horizontal").grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=5
        )
    
    def _load_and_train(self):
        """Load CSV and train model in background thread."""
        def train_worker():
            self.status_var.set("⏳ Loading data...")
            
            if not self.dm.load_csv():
                self._update_metrics()
                self.status_var.set("✗ Failed to load CSV")
                return
            
            if not self.dm.train_model(progress_callback=lambda msg: self.status_var.set(f"⏳ {msg}")):
                self.status_var.set("✗ Training failed")
                return
            
            self._update_metrics()
            self.status_var.set("✓ Model ready | Auto-predicting on input change")
            
            # Start Flask server if enabled
            if FLASK_ENABLED:
                self._start_flask_server()
        
        thread = threading.Thread(target=train_worker, daemon=True)
        thread.start()
    
    def _update_metrics(self):
        """Update metrics display."""
        try:
            text = self.metrics_display
            text.config(state="normal")
            text.delete("1.0", "end")
            
            if not self.dm.is_trained:
                text.insert("1.0", "⏳ Training in progress...\n")
            else:
                metrics = self.dm.metrics
                content = (
                    f"📊 Model: {MODEL_CONFIG['type']}\n"
                    f"📈 Samples: {len(self.dm.df)} (Train: {len(self.dm.y_train)}, Test: {len(self.dm.y_test)})\n"
                    f"\n--- Training Set ---\n"
                    f"R² Score:   {metrics['r2_train']:.4f}\n"
                    f"MAE:        {metrics['mae_train']:.2f}\n"
                    f"RMSE:       {metrics['rmse_train']:.2f}\n"
                    f"\n--- Test Set ---\n"
                    f"R² Score:   {metrics['r2_test']:.4f}\n"
                    f"MAE:        {metrics['mae_test']:.2f}\n"
                    f"RMSE:       {metrics['rmse_test']:.2f}\n"
                )
                text.insert("1.0", content)
            
            text.config(state="disabled")
        except Exception as e:
            print(f"Metrics update error: {e}")
    
    def _on_input_change(self, *args):
        """Auto-predict when inputs change."""
        if not self.dm.is_trained:
            return
        
        try:
            # Get input values
            values = {name: var.get() for name, var in self.input_vars.items()}
            
            # Validate all inputs have numeric values
            if any(np.isnan(v) for v in values.values()):
                self.prediction_var.set("--")
                return
            
            # Predict
            prediction = self.dm.predict(values)
            if prediction is not None:
                self.prediction_var.set(f"{prediction:.2f} MPa")
            else:
                self.prediction_var.set("Error")
                
        except Exception as e:
            self.prediction_var.set(f"Error: {str(e)[:10]}")
    
    def _load_example_values(self):
        """Load example values from first data row."""
        try:
            if self.dm.df is None:
                messagebox.showerror("Error", "Data not loaded")
                return
            
            example_row = self.dm.df.iloc[0]
            for param in self.dm.feature_params:
                if param.name in example_row.index:
                    self.input_vars[param.name].set(float(example_row[param.name]))
            
            messagebox.showinfo("Success", "Example values loaded from first row")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load example values: {e}")
    
    def _reset_inputs(self):
        """Reset all inputs to defaults."""
        for param in self.dm.feature_params:
            default = (param.min_val + param.max_val) / 2
            self.input_vars[param.name].set(default)
        self.prediction_var.set("--")
    
    def _start_flask_server(self):
        """Start Flask web server in background."""
        try:
            self.flask_app = create_flask_app(self.dm)
            
            if self.flask_app:
                def run_flask():
                    self.flask_app.run(host=FLASK_HOST, port=FLASK_PORT, debug=False, use_reloader=False)
                
                self.flask_thread = threading.Thread(target=run_flask, daemon=True)
                self.flask_thread.start()
                print(f"✓ Flask server started at http://{FLASK_HOST}:{FLASK_PORT}")
                
        except Exception as e:
            print(f"Flask startup error: {e}")
    
    def _open_web_dashboard(self):
        """Open web dashboard in browser."""
        import webbrowser
        url = f"http://{FLASK_HOST}:{FLASK_PORT}"
        try:
            webbrowser.open(url)
            messagebox.showinfo("Web Dashboard", f"Opening {url} in your browser...")
        except Exception as e:
            messagebox.showerror("Error", f"Could not open browser: {e}")


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Launch the application."""
    
    # Find data.csv near script location
    script_dir = Path(__file__).parent
    csv_path = script_dir / "data.csv"
    
    if not csv_path.exists():
        print(f"Error: {csv_path} not found")
        print("\nSearching nearby directories...")
        for candidate in script_dir.glob("**/*.csv"):
            print(f"  Found: {candidate}")
        sys.exit(1)
    
    # Initialize Tkinter
    root = tk.Tk()
    root.configure(bg=THEME["bg"])
    
    # Create data manager
    data_manager = DataManager(csv_path, FEATURE_PARAMETERS)
    
    # Create GUI
    gui = MLGUI(root, data_manager)
    
    # Run
    root.mainloop()


if __name__ == "__main__":
    main()
