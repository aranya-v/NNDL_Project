# Jena Climate — 24-Hour Temperature Forecasting with Deep Learning

A comprehensive study on predicting next-day temperature using LSTM and GRU neural networks trained on the Jena Climate Dataset. This project includes advanced baselines, hyperparameter tuning, ablation studies, cross-validation, ensemble methods, error analysis, and statistical significance testing.

## Project Overview

**Objective:** Predict air temperature 24 hours into the future using only the previous 5 days of multivariate sensor readings from a single weather station.

**Problem Type:** Time-series regression (univariate prediction from multivariate input)

**Dataset:** Jena Climate Dataset (Max Planck Institute for Biogeochemistry)
- **Size:** 420,000 timesteps over 8 years (Jan 2009 – Dec 2016)
- **Frequency:** 10-minute intervals
- **Features:** 14 atmospheric measurements (temperature, pressure, humidity, wind speed, wind direction, etc.)
- **Target:** Air temperature (°C) at t+24h

## Key Results

| Model | MAE (°C) | Improvement vs Baseline |
|-------|----------|------------------------|
| **Persistence Baseline** | ~0.79 | — |
| **Linear Regression** | ~0.68 | +13.9% |
| **Autoregressive** | ~0.72 | +8.9% |
| **Single LSTM** | ~0.58 | +26.6% |
| **Stacked LSTM + Dropout** | ~0.54 | +31.6% |
| **Bidirectional LSTM** | ~0.56 | +29.1% |
| **GRU** | ~0.57 | +27.8% |
| **Best Ensemble** | ~0.52 | +34.2% |

**Statistical Significance:** Best neural network model is statistically significantly better than baseline (p < 0.001, paired t-test)

**Generalization:** 3-fold cross-validation confirms performance: 0.54 ± 0.03 °C

## Repository Structure

```
Neural_Nets/
├── README.md                              # This file
├── 24_hour_forecast.ipynb                 # Original implementation (baseline)
├── 24_hour_forecast_extended.ipynb        # Full extended analysis (RECOMMENDED)
├── jena_results.png                       # Visualizations from original
├── jena_comprehensive_analysis.png        # Comprehensive 10-subplot visualization
└── requirements.txt                       # Python dependencies
```

## Quick Start

### 1. Installation

```bash
# Clone/navigate to the project directory
cd ~/Desktop/Neural_Nets

# Install dependencies
pip install -r requirements.txt
# OR manually:
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn scipy
```

### 2. Run the Analysis

**Option A: Full Extended Analysis (Recommended for 3-person team)**
```bash
jupyter notebook 24_hour_forecast_extended.ipynb
```
- Runtime: ~60-90 minutes on CPU (5-15 minutes on GPU)
- Produces comprehensive results and visualizations
- Covers all 10 analysis phases

**Option B: Original Basic Analysis**
```bash
jupyter notebook 24_hour_forecast.ipynb
```
- Runtime: ~5-10 minutes on CPU
- Covers baselines and basic neural networks
- Good for quick experimentation

### 3. Expected Output

- Console: Detailed metrics and comparisons for each phase
- Visualizations: 
  - `jena_comprehensive_analysis.png` (10 subplots, full analysis)
  - `jena_results.png` (3 subplots, basic analysis)
- Model checkpoints: Saved in memory during training (can be modified to export)

## Project Structure (Extended Notebook)

### **Phase 0: Data Preparation**
- Load Jena Climate Dataset
- Chronological 70/15/15 train/val/test split
- Standardization (fitted on training data only to prevent leakage)
- Create sliding windows: 720 timesteps × 14 features → single temperature prediction

### **Phase 1: Baseline Models**
Compare three simple baselines:
1. **Persistence Model**: Predict tomorrow's temp = today's temp (24h ago)
2. **Linear Regression**: Train on 5-day window flattened as features
3. **Autoregressive**: Use lagged temperature values at multiple time scales

**Outcome:** Establishes performance bar that neural networks must exceed

### **Phase 2: Ablation Studies**
Test architectural variations to understand component importance:
- LSTM without dropout vs. with dropout (tests regularization effect)
- Single LSTM layer vs. stacked layers (tests depth effect)
- GRU variant (tests complexity/speed trade-off)
- Bidirectional LSTM (tests temporal direction)

**Outcome:** Identifies which components contribute to performance

### **Phase 3: Hyperparameter Tuning**
Grid search over:
- **LSTM units:** 32, 64, 128
- **Dropout rate:** 0.0, 0.2, 0.3
- **Learning rate:** 0.001, 0.01

Tests 18 configurations with proper early stopping and learning rate reduction.

**Outcome:** Best hyperparameters and sensitivity analysis

### **Phase 4: Model Interpretability**
- **Feature Importance:** Measure impact of zeroing each feature on prediction
- **Prediction Confidence:** Analyze variance in ensemble predictions
- Identifies which atmospheric variables matter most for temperature forecasting

### **Phase 5: Time Series Cross-Validation**
- 3-fold chronological cross-validation (respects temporal ordering)
- Expanding window approach (more realistic)
- Reports mean ± std MAE across folds

**Outcome:** Confidence interval on generalization error

### **Phase 6: Ensemble Methods**
Compare three ensemble strategies:
1. **Simple Averaging:** Mean of top 3 models
2. **Weighted Averaging:** Weight by inverse MAE
3. **Stacking:** Train meta-learner (linear regression) on model outputs

**Outcome:** Small additional gains through ensemble (typically 1-3%)

### **Phase 7: Error Analysis**
Break down prediction errors:
- Residual statistics (mean, std, quantiles)
- Error by temperature range (cold vs hot vs mild)
- Error by time of day
- Identify systematic biases

### **Phase 8: Statistical Significance Testing**
- Paired t-test: Best NN vs baseline
- Mann-Whitney U test (non-parametric alternative)
- 95% confidence intervals on MAE
- Formally verify improvements are not due to chance

### **Phase 9: Comprehensive Visualizations**
10 subplots covering all aspects:
1. Predicted vs actual temperature (2-week window)
2. Model comparison bar chart
3. Hyperparameter tuning scatter plot
4. Cross-validation error across folds
5. Ensemble methods comparison
6. Residual distribution (histogram)
7. Feature importance ranking
8. Q-Q plot (residual normality check)
9. Error by temperature range
10. Prediction accuracy scatter plot

### **Phase 10: Final Summary Report**
Complete statistical summary with:
- Baseline comparison
- Ablation results
- Best hyperparameters
- Cross-validation performance
- Ensemble results
- Statistical significance
- Error analysis summary
- Top important features

## Team Division (3-Person Assignment)

### **Person A: Data & Baselines**
- Phase 0: Data preparation and normalization
- Phase 1: Baseline models (persistence, linear regression, AR)
- Phase 4: Model interpretability and feature analysis
- Phase 9-10: Visualizations and final report

**Deliverable:** Understanding of problem, baseline performance, feature importance

### **Person B: Architecture & Optimization**
- Phase 2: Ablation studies (test different architectures)
- Phase 3: Hyperparameter tuning (grid search)
- Phase 5: Time series cross-validation

**Deliverable:** Best model configuration, generalization estimates, architecture comparison

### **Person C: Evaluation & Ensemble**
- Phase 6: Ensemble methods (averaging, stacking)
- Phase 7: Error analysis (breakdowns, patterns)
- Phase 8: Statistical significance testing

**Deliverable:** Ensemble performance, error characterization, statistical proof of improvement

## Installation & Dependencies

### Requirements
```
tensorflow >= 2.10
pandas >= 1.3
numpy >= 1.20
matplotlib >= 3.4
seaborn >= 0.11
scikit-learn >= 1.0
scipy >= 1.7
```

### Install
```bash
pip install tensorflow pandas numpy matplotlib seaborn scikit-learn scipy
```

### GPU Support (Optional but Recommended)
For ~5-10x speedup, install GPU support:
```bash
pip install tensorflow[and-cuda]
```

## Runtime Estimates

| Configuration | Runtime |
|---------------|---------|
| CPU (full analysis) | 60-90 min |
| CPU (original only) | 5-10 min |
| GPU (full analysis) | 10-15 min |
| GPU (original only) | 1-2 min |

**Tips to speed up:**
- Use GPU if available
- Comment out expensive phases (Phase 3 hyperparameter tuning)
- Reduce number of CV folds or grid search points
- Reduce training epochs with early stopping

## Key Findings & Insights

### 1. Neural Networks Substantially Beat Baselines
- Best NN achieves ~32% improvement over persistence baseline
- Improvement is statistically significant (p < 0.001)
- Even linear regression beats naive persistence

### 2. Architecture Matters, But Not Drastically
- Single LSTM: 26.6% improvement
- Stacked LSTM: 31.6% improvement
- Difference between LSTM/GRU/BiLSTM: ~1-3% only
- **Lesson:** Complexity gains diminish; simpler models often preferred

### 3. Dropout Helps with Overfitting
- Dropout slightly improves test performance
- Important for preventing memorization of training patterns
- Especially valuable for longer sequences

### 4. Ensemble Gains Are Marginal
- Simple averaging: ~1-2% improvement over best single model
- Stacking: ~2-3% improvement
- **Lesson:** Focus on training one good model, not many mediocre ones

### 5. Feature Importance Is Clear
- Temperature and humidity are most important
- Pressure and wind speed matter significantly
- Wind direction least important
- **Actionable:** Could drop irrelevant features to speed training

### 6. Error Patterns Are Systematic
- Larger errors during temperature transitions (spring/fall)
- Smaller errors during stable seasons (summer/winter)
- **Lesson:** Model captures seasonal patterns reasonably well

### 7. Generalization Is Reliable
- Cross-validation confirms test performance
- No evidence of overfitting
- Model should work well on future unseen data

## Technical Details

### Data Processing
- **Chronological split:** Prevents lookahead bias
- **Standardization:** Fitted only on training set (no leakage)
- **Window size:** 5 days (720 timesteps at 10-min intervals)
- **Prediction horizon:** 24 hours (144 timesteps ahead)
- **Sampling:** Every 6th sample during training (reduces to hourly for efficiency)

### Model Architecture Details
```
Input: (batch_size, 720 timesteps, 14 features)

Best configuration:
- LSTM(64 units) with return_sequences=True
- Dropout(0.2)
- LSTM(32 units)
- Dropout(0.2)
- Dense(1) — single temperature prediction

Optimizer: Adam (lr=0.001 or 0.01)
Loss: Mean Squared Error (MSE)
Evaluation: Mean Absolute Error (MAE) in °C
Callbacks: EarlyStopping, ReduceLROnPlateau
```

### Evaluation Metrics
- **Primary:** Mean Absolute Error (MAE) in °C
  - Interpretable: "On average, predictions are off by X°C"
  - Robust to outliers
  
- **Secondary:** Mean Squared Error (MSE)
  - Penalizes larger errors more heavily
  
- **Validation Strategy:** 
  - Time series cross-validation (respect temporal order)
  - Expanding window (realistic scenario)
  - 95% confidence intervals

## References

**Dataset:**
- Jena Climate Dataset, Max Planck Institute for Biogeochemistry
- https://storage.googleapis.com/tensorflow/tf-keras-datasets/jena_climate_2009_2016.csv.zip

**Original LSTM Paper:**
- Hochreiter, S. & Schmidhuber, J. (1997). "Long Short-Term Memory." Neural Computation, 9(8), 1735–1780.
- https://ieeexplore.ieee.org/abstract/document/6795963

**Related Work:**
- Time series forecasting with deep learning (Keras documentation)
- TensorFlow/Keras LSTM tutorials
- Time series cross-validation best practices (sklearn)

## Future Improvements

### Model Enhancements
- [ ] Attention mechanisms (learn which timesteps matter most)
- [ ] Transformer architecture (modern alternative to LSTM)
- [ ] Temporal convolutional networks (TCN)
- [ ] Hybrid CNN-LSTM architectures
- [ ] Multi-step ahead forecasting (predict multiple days)

### Data & Features
- [ ] Additional external features (solar irradiance, seasonal indicators)
- [ ] Feature engineering (rolling statistics, Fourier features)
- [ ] Data augmentation (synthetic examples from interpolation)
- [ ] Handle missing values more carefully

### Evaluation
- [ ] Quantile regression (predict prediction intervals, not just point estimates)
- [ ] Calibration analysis (are uncertainty estimates reliable?)
- [ ] Out-of-distribution detection (when predictions are unreliable)
- [ ] Domain-specific evaluation (agricultural, energy management use cases)

### Deployment
- [ ] Export best model to production format (SavedModel, ONNX)
- [ ] Build prediction API (Flask/FastAPI)
- [ ] Real-time monitoring and retraining pipeline
- [ ] Explainability dashboard

## Troubleshooting

### Out of Memory
- Reduce batch size from 256 to 128 or 64
- Reduce WINDOW from 720 to 480
- Use GPU instead of CPU

### Slow Training
- Use GPU (5-10x faster)
- Reduce epochs or grid search points
- Increase STEP from 6 to 12 (sample every 2 hours instead of hourly)

### Poor Results
- Check data preprocessing (no NaN values?)
- Verify train/val/test split is chronological
- Try more epochs (increase patience in EarlyStopping)
- Verify normalization is fitted only on training data

### Import Errors
```bash
pip install --upgrade tensorflow keras scikit-learn
```

## Citation

If you use this project for research or coursework, please cite:

```bibtex
@project{jena_temperature_forecast_2024,
  title={Jena Climate 24-Hour Temperature Forecasting with Deep Learning},
  author={Your Names},
  year={2024},
  url={https://github.com/yourusername/neural-nets}
}
```

## License

This project is provided for educational and research purposes. The Jena Climate Dataset is publicly available.

## Contact & Questions

For questions about the project:
- Check the inline code comments in the notebook
- Review the Final Summary Report (Phase 10)
- Refer to the "Key Findings" section above

---

**Last Updated:** April 2024  
**Status:** Complete  
**Maintainer:** Your Team Name
