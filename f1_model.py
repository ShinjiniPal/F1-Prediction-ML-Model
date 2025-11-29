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


available_years = races['year'].unique()
target_year = 2025
reference_year = 2024  

if reference_year not in available_years:
    raise ValueError(f"{reference_year} data is required to predict {target_year} season.")

print(f"📅 Available years in dataset: {sorted(available_years)}")
print(f"🎯 Predicting {target_year} season using {reference_year} drivers/teams")


races_reference = races[races['year'] == reference_year].copy()
print(f"🏁 {reference_year} Season: {len(races_reference)} races found")


print(f"📋 Races in {reference_year}:")
print(races_reference[['name', 'date', 'round']].head())

results_target = results.merge(races_reference[['raceId', 'round', 'name', 'circuitId', 'date']], on='raceId')
results_target = results_target.merge(drivers[['driverId', 'code', 'forename', 'surname', 'nationality']], on='driverId')
results_target = results_target.merge(constructors[['constructorId', 'name', 'nationality']], on='constructorId', suffixes=('_driver', '_constructor'))
results_target = results_target.merge(circuits[['circuitId', 'name', 'country']], on='circuitId', suffixes=('_race', '_circuit'))

# Add driver full name and team
results_target['driver_name'] = results_target['forename'] + ' ' + results_target['surname']
results_target['team'] = results_target['name_constructor']  # Constructor name

print(f"🔍 Columns in results: {list(results_target.columns)}")

# Clean and convert position data
print("🔄 Cleaning and converting position data...")
results_target['position'] = pd.to_numeric(results_target['position'], errors='coerce')
results_target['grid'] = pd.to_numeric(results_target['grid'], errors='coerce')
results_target['points'] = pd.to_numeric(results_target['points'], errors='coerce')
results_target['laps'] = pd.to_numeric(results_target['laps'], errors='coerce')


# Remove rows where position is NaN (DNF, DNS, etc.)
results_clean = results_target.dropna(subset=['position']).copy()
print(f"📊 {reference_year} Results: {len(results_clean)} finished races from {results_clean['driver_name'].nunique()} drivers")


def calculate_driver_metrics(df):
    """Calculate comprehensive driver performance metrics"""
    # Basic metrics using safe aggregation
    basic_metrics = df.groupby(['driver_name', 'team']).agg({
        'points': ['sum', 'mean'],
        'position': 'count',
        'grid': 'mean',
        'laps': 'sum'
    }).round(2)
    basic_metrics.columns = ['total_points', 'avg_points', 'races_finished', 'avg_grid_position', 'total_laps']
    basic_metrics = basic_metrics.reset_index()
    # Calculate additional metrics manually
    wins = df[df['position'] == 1].groupby(['driver_name', 'team']).size().reset_index(name='wins')
    podiums = df[df['position'] <= 3].groupby(['driver_name', 'team']).size().reset_index(name='podiums')
    top10s = df[df['position'] <= 10].groupby(['driver_name', 'team']).size().reset_index(name='top10s')
    # Calculate average finish position separately
    avg_finish = df.groupby(['driver_name', 'team'])['position'].mean().round(2).reset_index(name='avg_finish_position')
    # Merge all metrics
    metrics = basic_metrics.merge(avg_finish, on=['driver_name', 'team'], how='left')
    metrics = metrics.merge(wins, on=['driver_name', 'team'], how='left')
    metrics = metrics.merge(podiums, on=['driver_name', 'team'], how='left')
    metrics = metrics.merge(top10s, on=['driver_name', 'team'], how='left')
    # Fill NaN values with 0
    metrics[['wins', 'podiums', 'top10s']] = metrics[['wins', 'podiums', 'top10s']].fillna(0)
    # Calculate rates and efficiencies
    metrics['points_per_race'] = (metrics['total_points'] / metrics['races_finished']).round(2)
    metrics['win_rate'] = (metrics['wins'] / metrics['races_finished'] * 100).round(2)
    metrics['podium_rate'] = (metrics['podiums'] / metrics['races_finished'] * 100).round(2)
    metrics['top10_rate'] = (metrics['top10s'] / metrics['races_finished'] * 100).round(2)
    # Calculate position gains
    position_gains = []
    for (driver, team), group in df.groupby(['driver_name', 'team']):
        valid_races = group.dropna(subset=['grid', 'position'])
        if len(valid_races) > 0:
            avg_gain = (valid_races['grid'] - valid_races['position']).mean()
        else:
            avg_gain = 0
        position_gains.append({'driver_name': driver, 'team': team, 'avg_position_gain': round(avg_gain, 2)})
    position_gains_df = pd.DataFrame(position_gains)
    metrics = metrics.merge(position_gains_df, on=['driver_name', 'team'], how='left')
    return metrics

driver_metrics = calculate_driver_metrics(results_clean)

print("🎯 Analyzing qualifying performance...")
qualifying_target = qualifying.merge(races_reference[['raceId', 'round', 'name']], on='raceId')
qualifying_target = qualifying_target.merge(drivers[['driverId', 'code', 'forename', 'surname']], on='driverId')
qualifying_target = qualifying_target.merge(constructors[['constructorId', 'name']], on='constructorId', suffixes=('_driver', '_constructor'))
qualifying_target['driver_name'] = qualifying_target['forename'] + ' ' + qualifying_target['surname']
qualifying_target['team'] = qualifying_target['name_constructor']

print(f"🔍 Columns in qualifying: {list(qualifying_target.columns)}")

# Clean qualifying data
qualifying_target['position'] = pd.to_numeric(qualifying_target['position'], errors='coerce')

# Calculate basic qualifying metrics
qualifying_metrics = qualifying_target.groupby(['driver_name', 'team']).agg({
    'position': ['mean', 'min', 'max', 'count']
}).round(2)
qualifying_metrics.columns = ['avg_qualifying', 'best_qualifying', 'worst_qualifying', 'qualifying_count']
qualifying_metrics = qualifying_metrics.reset_index()

# Calculate pole positions
pole_positions = qualifying_target[qualifying_target['position'] == 1] \
    .groupby(['driver_name', 'team']).size().reset_index(name='pole_count')

# Calculate qualifying consistency (std deviation)
qual_std = qualifying_target.groupby(['driver_name', 'team'])['position'] \
    .std().reset_index(name='qualifying_std')

# Merge enhancements
qualifying_metrics = qualifying_metrics.merge(pole_positions, on=['driver_name', 'team'], how='left') \
                                       .merge(qual_std, on=['driver_name', 'team'], how='left') \
                                       .fillna(0)  # Fill NaNs if driver has no poles or std

print("✅ Qualifying metrics calculated:")
print(qualifying_metrics.head())


# Merge qualifying metrics
driver_metrics = driver_metrics.merge(qualifying_metrics, on=['driver_name', 'team'], how='left')

