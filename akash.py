import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# ==== DATA IMPORT ====
# Load the sales dataset
data = pd.read_csv('sales.csv')

# ==== DATA PREPARATION ====
# Remove the unnamed index column if it exists
if data.columns[0] == 'Unnamed: 0':
    data = data.drop(data.columns[0], axis=1)

# Handle missing values, duplicates, and outliers
data = data.drop_duplicates()
for col in ['Sales', 'TV', 'Radio', 'Newspaper']:
    data[col] = data[col].replace([np.inf, -np.inf], np.nan)
    data = data[data[col] < data[col].quantile(0.99)]  # Remove top 1% as outliers
data = data.fillna(data.median())

# ==== FEATURE ENGINEERING ====
# Create interaction features between advertising channels
data['TV_Radio'] = data['TV'] * data['Radio']
data['TV_Newspaper'] = data['TV'] * data['Newspaper']
data['Radio_Newspaper'] = data['Radio'] * data['Newspaper']
data['Total_Spend'] = data['TV'] + data['Radio'] + data['Newspaper']

# Create ratio features
data['TV_Ratio'] = data['TV'] / (data['Total_Spend'] + 1e-8)  # Add small value to avoid division by zero
data['Radio_Ratio'] = data['Radio'] / (data['Total_Spend'] + 1e-8)
data['Newspaper_Ratio'] = data['Newspaper'] / (data['Total_Spend'] + 1e-8)

# Create polynomial features for TV (often the strongest predictor)
data['TV_Squared'] = data['TV'] ** 2
data['TV_Sqrt'] = np.sqrt(data['TV'])

# Lag features (using row index as time proxy)
data = data.reset_index(drop=True)
data['Sales_Lag1'] = data['Sales'].shift(1)
data['Sales_MA3'] = data['Sales'].rolling(window=3).mean()

# ==== TRAIN/TEST SPLIT ====
feature_cols = [
    'TV', 'Radio', 'Newspaper',
    'TV_Radio', 'TV_Newspaper', 'Radio_Newspaper',
    'Total_Spend', 'TV_Ratio', 'Radio_Ratio', 'Newspaper_Ratio',
    'TV_Squared', 'TV_Sqrt',
    'Sales_Lag1', 'Sales_MA3'
]
# Remove samples with missing lag features (for first rows)
final_data = data.dropna(subset=feature_cols + ['Sales'])
X = final_data[feature_cols]
y = final_data['Sales']

X_train, X_test, y_train, y_test = train_test_split(X, y, shuffle=False, test_size=0.2)

# ==== SCALING ====
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ==== MODELING ====
models = {
    'Linear': LinearRegression(),
    'Ridge': Ridge(),
    'Lasso': Lasso(),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    results[name] = {
        'RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'MAE': mean_absolute_error(y_test, y_pred),
        'R2': r2_score(y_test, y_pred)
    }
    print(f"{name}: RMSE={results[name]['RMSE']:.2f}, MAE={results[name]['MAE']:.2f}, R2={results[name]['R2']:.3f}")

# ==== IMPACT ANALYSIS (What-if Scenarios) ====
def simulate_sales(scaler, model, base_row, tv_increase=0.10, radio_increase=0.10, newspaper_increase=0.10):
    test = base_row.copy()
    test['TV'] *= (1 + tv_increase)
    test['Radio'] *= (1 + radio_increase)
    test['Newspaper'] *= (1 + newspaper_increase)
    
    # Recalculate derived features
    test['TV_Radio'] = test['TV'] * test['Radio']
    test['TV_Newspaper'] = test['TV'] * test['Newspaper']
    test['Radio_Newspaper'] = test['Radio'] * test['Newspaper']
    test['Total_Spend'] = test['TV'] + test['Radio'] + test['Newspaper']
    test['TV_Ratio'] = test['TV'] / (test['Total_Spend'] + 1e-8)
    test['Radio_Ratio'] = test['Radio'] / (test['Total_Spend'] + 1e-8)
    test['Newspaper_Ratio'] = test['Newspaper'] / (test['Total_Spend'] + 1e-8)
    test['TV_Squared'] = test['TV'] ** 2
    test['TV_Sqrt'] = np.sqrt(test['TV'])
    
    test_scaled = scaler.transform([test])
    return model.predict(test_scaled)[0]

base = X_test.iloc[-1]  # Last point as baseline
model = models['Random Forest']  # Use best performing model

print("\n=== ADVERTISING IMPACT ANALYSIS ===")
print("Baseline sales prediction:", model.predict(scaler.transform([base]))[0])

# Test different advertising scenarios
scenarios = [
    (0.20, 0, 0, "TV +20%"),
    (0, 0.20, 0, "Radio +20%"),
    (0, 0, 0.20, "Newspaper +20%"),
    (0.10, 0.10, 0, "TV +10%, Radio +10%"),
    (0.20, 0.20, 0.20, "All channels +20%")
]

for tv_inc, radio_inc, news_inc, description in scenarios:
    forecast = simulate_sales(scaler, model, base, tv_inc, radio_inc, news_inc)
    print(f'{description}: Forecasted sales = {forecast:.2f}')

# ==== EDA Visualization ====
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

# 1. Actual vs Predicted
axes[0, 0].scatter(y_test, model.predict(X_test_scaled), alpha=0.6)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Actual Sales')
axes[0, 0].set_ylabel('Predicted Sales')
axes[0, 0].set_title('Actual vs Predicted Sales')

# 2. Feature importance
feature_importance = model.feature_importances_
feature_names = feature_cols
sorted_idx = np.argsort(feature_importance)[::-1]
axes[0, 1].barh(range(len(feature_names)), feature_importance[sorted_idx])
axes[0, 1].set_yticks(range(len(feature_names)))
axes[0, 1].set_yticklabels([feature_names[i] for i in sorted_idx])
axes[0, 1].set_xlabel('Feature Importance')
axes[0, 1].set_title('Feature Importance')

# 3. TV vs Sales
axes[1, 0].scatter(final_data['TV'], final_data['Sales'], alpha=0.6)
axes[1, 0].set_xlabel('TV Advertising Spend')
axes[1, 0].set_ylabel('Sales')
axes[1, 0].set_title('TV Advertising vs Sales')

# 4. Total Spend vs Sales
axes[1, 1].scatter(final_data['Total_Spend'], final_data['Sales'], alpha=0.6)
axes[1, 1].set_xlabel('Total Advertising Spend')
axes[1, 1].set_ylabel('Sales')
axes[1, 1].set_title('Total Advertising vs Sales')

plt.tight_layout()
plt.show()

# Print summary statistics
print(f"\n=== DATASET SUMMARY ===")
print(f"Total samples: {len(final_data)}")
print(f"Features used: {len(feature_cols)}")
print(f"Training samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")
print(f"\nSales statistics:")
print(f"Mean: {final_data['Sales'].mean():.2f}")
print(f"Std: {final_data['Sales'].std():.2f}")
print(f"Min: {final_data['Sales'].min():.2f}")
print(f"Max: {final_data['Sales'].max():.2f}")
