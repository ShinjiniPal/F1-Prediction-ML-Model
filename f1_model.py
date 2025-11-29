from sklearn.model_selection import TimeSeriesSplit, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, mean_squared_error
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
import xgboost as xgb
from scipy import stats
import joblib
import pandas as pd

import matplotlib.pyplot as plt
# Set up plotting style
plt.style.use('seaborn-v0_8')
print("🚀 Loading F1 datasets...")


#loading the files 

races = pd.read_csv('races.csv')
drivers = pd.read_csv('drivers.csv')
constructors = pd.read_csv('constructors.csv')
results = pd.read_csv('results.csv')
qualifying = pd.read_csv('qualifying.csv')
lap_times = pd.read_csv('lap_times.csv')
pit_stops = pd.read_csv('pit_stops.csv')
driver_standings = pd.read_csv('driver_standings.csv')
circuits = pd.read_csv('circuits.csv')
print("✅ Datasets loaded successfully!")

