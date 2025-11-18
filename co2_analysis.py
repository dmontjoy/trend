#!/usr/bin/env python3
"""
CO2 Data Analysis - Mauna Loa Observatory
Analyzing long-term trends in atmospheric CO2 concentration
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load the data
print("Loading CO2 data...")
# Skip the header lines (first 57 lines are header/description)
df = pd.read_csv('CO2.csv', skiprows=57, header=None,
                 names=['Year', 'Month', 'Excel_Date', 'Date_Decimal',
                        'CO2', 'CO2_Season_Adj', 'Fit', 'Fit_Season_Adj',
                        'CO2_Filled', 'CO2_Season_Adj_Filled'],
                 skipinitialspace=True)

print(f"Original data shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head(10))

# Extract column 5 (CO2 concentration) - this is index 4 (0-indexed)
print(f"\nUnique values to check for missing data indicators:")
print(f"Number of -99.99 values: {(df['CO2'] == -99.99).sum()}")

# Clean the data by removing missing values (-99.99)
df_clean = df[df['CO2'] != -99.99].copy()
print(f"\nCleaned data shape: {df_clean.shape}")
print(f"Removed {df.shape[0] - df_clean.shape[0]} missing data points")

# Create time variable t_n (fractions of years after Jan 15, 1958)
# t_n = n/12 - 1/24 where n corresponds to Jan 1958
# n = 1 for Jan 1958, n = 2 for Feb 1958, etc.
# We need to calculate n based on year and month

# Calculate n: months since January 1958
df_clean['n'] = (df_clean['Year'] - 1958) * 12 + df_clean['Month']

# Calculate t_n = n/12 - 1/24
df_clean['t'] = df_clean['n'] / 12 - 1/24

print(f"\nTime variable t_n created:")
print(f"First t value: {df_clean['t'].iloc[0]:.4f} (corresponds to {df_clean['Year'].iloc[0]}-{df_clean['Month'].iloc[0]:02d})")
print(f"Last t value: {df_clean['t'].iloc[-1]:.4f} (corresponds to {df_clean['Year'].iloc[-1]}-{df_clean['Month'].iloc[-1]:02d})")

# Split data into training (80%) and test (20%) sets
train_size = int(0.8 * len(df_clean))
df_train = df_clean.iloc[:train_size].copy()
df_test = df_clean.iloc[train_size:].copy()

print(f"\nData split:")
print(f"Training set: {len(df_train)} samples ({len(df_train)/len(df_clean)*100:.1f}%)")
print(f"Test set: {len(df_test)} samples ({len(df_test)/len(df_clean)*100:.1f}%)")
print(f"Training period: {df_train['Year'].iloc[0]}-{df_train['Month'].iloc[0]:02d} to {df_train['Year'].iloc[-1]}-{df_train['Month'].iloc[-1]:02d}")
print(f"Test period: {df_test['Year'].iloc[0]}-{df_test['Month'].iloc[0]:02d} to {df_test['Year'].iloc[-1]}-{df_test['Month'].iloc[-1]:02d}")

# Fit simple linear model T(t) = a + bt on training data
print("\nFitting linear model T(t) = a + bt...")
X_train = df_train[['t']].values
y_train = df_train['CO2'].values

X_test = df_test[['t']].values
y_test = df_test['CO2'].values

# Fit the model
model = LinearRegression()
model.fit(X_train, y_train)

# Get coefficients
a = model.intercept_
b = model.coef_[0]

print(f"\nLinear Model Coefficients:")
print(f"T(t) = {a:.4f} + {b:.4f}*t")
print(f"Intercept (a): {a:.4f} ppm")
print(f"Slope (b): {b:.4f} ppm/year")

# Make predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Calculate metrics
train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

print(f"\nModel Performance:")
print(f"Training RMSE: {train_rmse:.4f} ppm")
print(f"Test RMSE: {test_rmse:.4f} ppm")
print(f"Training R²: {train_r2:.4f}")
print(f"Test R²: {test_r2:.4f}")

# Calculate residuals
df_train['residual'] = y_train - y_train_pred
df_test['residual'] = y_test - y_test_pred

print(f"\nResidual Statistics (Training):")
print(f"Mean: {df_train['residual'].mean():.4f} ppm")
print(f"Std: {df_train['residual'].std():.4f} ppm")
print(f"Min: {df_train['residual'].min():.4f} ppm")
print(f"Max: {df_train['residual'].max():.4f} ppm")

# Create visualization
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Data and Linear Fit
ax1 = axes[0]
ax1.scatter(df_train['t'], df_train['CO2'], alpha=0.5, s=20, label='Training Data', color='blue')
ax1.scatter(df_test['t'], df_test['CO2'], alpha=0.5, s=20, label='Test Data', color='orange')
ax1.plot(df_clean['t'], model.predict(df_clean[['t']]), 'r-', linewidth=2,
         label=f'Linear Fit: T(t) = {a:.2f} + {b:.2f}t')
ax1.axvline(x=df_train['t'].iloc[-1], color='green', linestyle='--', linewidth=1.5,
            label='Train/Test Split', alpha=0.7)
ax1.set_xlabel('Time t (years after Jan 15, 1958)', fontsize=12)
ax1.set_ylabel('CO₂ Concentration (ppm)', fontsize=12)
ax1.set_title('Mauna Loa CO₂ Concentration: Data and Linear Trend', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Add text box with statistics
textstr = f'Training R² = {train_r2:.4f}\nTest R² = {test_r2:.4f}\nTest RMSE = {test_rmse:.2f} ppm'
props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
ax1.text(0.02, 0.98, textstr, transform=ax1.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

# Plot 2: Residuals
ax2 = axes[1]
ax2.scatter(df_train['t'], df_train['residual'], alpha=0.5, s=20, label='Training Residuals', color='blue')
ax2.scatter(df_test['t'], df_test['residual'], alpha=0.5, s=20, label='Test Residuals', color='orange')
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax2.axvline(x=df_train['t'].iloc[-1], color='green', linestyle='--', linewidth=1.5,
            label='Train/Test Split', alpha=0.7)
ax2.set_xlabel('Time t (years after Jan 15, 1958)', fontsize=12)
ax2.set_ylabel('Residual (ppm)', fontsize=12)
ax2.set_title('Residuals from Linear Trend', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# Add text box with residual statistics
textstr = f'Residual Std = {df_train["residual"].std():.2f} ppm\nResidual Range = [{df_train["residual"].min():.2f}, {df_train["residual"].max():.2f}] ppm'
ax2.text(0.02, 0.98, textstr, transform=ax2.transAxes, fontsize=10,
        verticalalignment='top', bbox=props)

plt.tight_layout()
plt.savefig('co2_linear_fit.png', dpi=300, bbox_inches='tight')
print(f"\nPlot saved as 'co2_linear_fit.png'")
plt.show()

# Save the cleaned data with predictions
df_clean_with_pred = pd.concat([df_train, df_test])
df_clean_with_pred['T_predicted'] = model.predict(df_clean_with_pred[['t']])
df_clean_with_pred.to_csv('co2_cleaned_with_predictions.csv', index=False)
print(f"Cleaned data with predictions saved as 'co2_cleaned_with_predictions.csv'")

print("\n" + "="*80)
print("ANALYSIS COMPLETE")
print("="*80)
