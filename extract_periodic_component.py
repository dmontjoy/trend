#!/usr/bin/env python3
"""
Extract Periodic Component from CO2 Time Series
After removing the deterministic linear trend, compute average residuals by month
to extract the periodic (seasonal) signal.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load the cleaned data with predictions and residuals
print("Loading CO2 data with residuals...")
df = pd.read_csv('co2_cleaned_with_predictions.csv')

print(f"Data shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

# The residuals are already computed: residual = CO2 - T_predicted
# where T_predicted is the linear trend

print(f"\nResidual statistics:")
print(f"Mean: {df['residual'].mean():.6f} ppm")
print(f"Std: {df['residual'].std():.4f} ppm")
print(f"Min: {df['residual'].min():.4f} ppm")
print(f"Max: {df['residual'].max():.4f} ppm")

# Group residuals by month and compute the average for each month
print("\nComputing average residual for each month...")
monthly_avg_residuals = df.groupby('Month')['residual'].mean()

print(f"\nPeriodic Signal S(month) - Average residuals by month:")
print("="*60)
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
               'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

for month in range(1, 13):
    if month in monthly_avg_residuals.index:
        print(f"{month_names[month-1]:3s} (Month {month:2d}): S = {monthly_avg_residuals[month]:8.4f} ppm")

print("="*60)

# Report specific values for January and February
print("\n" + "="*60)
print("REQUESTED VALUES:")
print("="*60)
if 1 in monthly_avg_residuals.index:
    print(f"Periodic signal for JANUARY: S(Jan) = {monthly_avg_residuals[1]:.4f} ppm")
else:
    print("No data available for January")

if 2 in monthly_avg_residuals.index:
    print(f"Periodic signal for FEBRUARY: S(Feb) = {monthly_avg_residuals[2]:.4f} ppm")
else:
    print("No data available for February")
print("="*60)

# Create a visualization of the periodic component
fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# Plot 1: Residuals over time with monthly averages highlighted
ax1 = axes[0]
ax1.scatter(df['t'], df['residual'], alpha=0.3, s=10, label='Residuals', color='gray')
ax1.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax1.set_xlabel('Time t (years after Jan 15, 1958)', fontsize=12)
ax1.set_ylabel('Residual (ppm)', fontsize=12)
ax1.set_title('Residuals from Linear Trend', fontsize=14, fontweight='bold')
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)

# Plot 2: Periodic signal (average residual by month)
ax2 = axes[1]
months = list(range(1, 13))
values = [monthly_avg_residuals[m] if m in monthly_avg_residuals.index else 0 for m in months]

ax2.plot(months, values, 'o-', linewidth=2, markersize=8, color='blue', label='Periodic Signal S(month)')
ax2.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax2.set_xlabel('Month', fontsize=12)
ax2.set_ylabel('Average Residual (ppm)', fontsize=12)
ax2.set_title('Periodic Component: Average Residual by Month', fontsize=14, fontweight='bold')
ax2.set_xticks(months)
ax2.set_xticklabels(month_names)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

# Add text annotations for Jan and Feb
if 1 in monthly_avg_residuals.index:
    ax2.annotate(f'Jan: {monthly_avg_residuals[1]:.4f}',
                xy=(1, monthly_avg_residuals[1]),
                xytext=(1, monthly_avg_residuals[1] + 0.5),
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

if 2 in monthly_avg_residuals.index:
    ax2.annotate(f'Feb: {monthly_avg_residuals[2]:.4f}',
                xy=(2, monthly_avg_residuals[2]),
                xytext=(2, monthly_avg_residuals[2] + 0.5),
                fontsize=9, ha='center',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig('periodic_component.png', dpi=300, bbox_inches='tight')
print(f"\nPlot saved as 'periodic_component.png'")
plt.show()

# Save the monthly average residuals
monthly_df = pd.DataFrame({
    'Month': list(range(1, 13)),
    'Month_Name': month_names,
    'Periodic_Signal': values
})
monthly_df.to_csv('periodic_signal.csv', index=False)
print(f"Periodic signal values saved as 'periodic_signal.csv'")

print("\n" + "="*80)
print("PERIODIC COMPONENT EXTRACTION COMPLETE")
print("="*80)
