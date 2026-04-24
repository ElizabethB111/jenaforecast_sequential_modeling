Temperature Forecasting with Sequential Deep Learning Models
Predicting the next 24 hours of temperature from the past 72 hours of weather observations using the Jena Climate Dataset. This project benchmarks four deep learning architectures — Simple RNN, LSTM, LSTM with Self-Attention, and a Transformer — against two statistical baselines.

Project Overview
GoalForecast hourly temperature 24 steps ahead using a 72-hour input windowDatasetJena Climate Dataset (2009–2016)Target variableTemperature in °C (T (degC))Evaluation metricMAE and RMSE in °C (on held-out test set)

Repository Structure
├── 3_Sequential_Model_revised.ipynb   # Main notebook: EDA, modeling, evaluation
├── jena_climate_2009_2016.csv         # Raw dataset (download separately — see Kaggle link within notebook or below)
└── README.md

Dataset
The raw data file (jena_climate_2009_2016.csv) is not included in this repository due to file size. Download it directly from Kaggle:
🔗 https://www.kaggle.com/datasets/mnassrib/jena-climate
Place the CSV in the project root directory before running the notebook.

Setup & Requirements
Python 3.9+ is recommended. Install dependencies via pip:
bashpip install tensorflow pandas numpy scikit-learn matplotlib
Or with conda:
bashconda install tensorflow pandas numpy scikit-learn matplotlib

The notebook was developed with TensorFlow 2.x. GPU acceleration is optional but recommended for training the Transformer model.


Notebook Walkthrough
The notebook is organized into the following stages:
1. Data Loading & Cleaning

Load raw 10-minute observations and parse timestamps
Replace invalid wind-speed sentinel values (-9999) with interpolated values
Downsample to hourly frequency by keeping every 6th row

2. Exploratory Data Analysis (EDA)

Full temperature time series plot
Average temperature by month (seasonal pattern)
Average temperature by hour of day (diurnal pattern)
Distribution of temperature values

3. Feature Engineering

Wind speed + direction decomposed into x/y vector components
Cyclical sine/cosine features for time of day and time of year
Raw date column and angular wind direction dropped from model inputs

4. Train/Validation/Test Split

Chronological 70% / 15% / 15% split (no shuffling across time)
All features standardized using training-set mean and standard deviation only

5. Windowing

Input window: 72 hours
Forecast horizon: 24 hours
Implemented with tf.keras.utils.timeseries_dataset_from_array

6. Models
ModelDescriptionPersistence BaselineRepeat last known temperature for all 24 stepsSeasonal Naive (24h lag)Repeat readings from exactly 24 hours priorSimple RNNSingle-layer SimpleRNN (64 units) + Dense headLSTMLSTM (64 units) + Dropout(0.2) + Dense headLSTM + Self-AttentionLSTM with return_sequences + Attention layerTuned Transformer3-block Transformer encoder with positional embeddings
7. Training

Optimizer: Adam (learning rate 1e-3 for RNN/LSTM, 5e-4 for Transformer)
Loss: MSE
Callbacks: EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
Max epochs: 40

8. Evaluation

Overall MAE and RMSE in °C across all test windows
Horizon-wise MAE: error broken down by each of the 24 forecast steps
Grouped evaluation: performance by season (Winter/Spring/Summer/Fall) and temperature regime (Cold / Cool / Mild / Warm)
Example forecast window plots comparing the best model vs. seasonal naive baseline


Key Findings

LSTM and LSTM + Attention consistently outperformed all other models on the test set, achieving MAEs in the low 1–2 °C range for near-term forecast hours.
The Seasonal Naive baseline was surprisingly competitive — simply repeating yesterday's readings captures the strong daily temperature cycle.
The Tuned Transformer, despite being the most complex architecture, did not surpass the LSTM variants, suggesting that on this dataset size and horizon, recurrent models remain the stronger choice.
All models degraded across the 24-hour horizon (higher error further into the future), but LSTM-based models showed the least degradation.
Models performed worst in winter and summer (larger swings) and best in mild-temperature regimes, which is consistent with the higher volatility at temperature extremes.


Reproducibility
A global random seed of 42 is set for Python, NumPy, and TensorFlow at the top of the notebook. Results may vary slightly across hardware and TensorFlow versions due to non-deterministic GPU operations.

Potential Improvements

Multi-station data — incorporating nearby weather stations to capture spatial patterns
Probabilistic forecasting — outputting prediction intervals rather than point estimates
Ensemble modeling — combining top models to reduce variance
External NWP features — using numerical weather prediction output (e.g., NOAA GFS) as additional inputs
Systematic hyperparameter search — AutoML or Optuna tuning for the Transformer


License
This project is released for academic and educational use. The Jena Climate Dataset is made available by the Max Planck Institute for Biogeochemistry.
