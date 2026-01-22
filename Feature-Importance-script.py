#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 14 21:10:53 2024

@author: souviksmacbook2
"""


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

df = pd.read_csv('./Single_Intensity_alldata.csv') # this will automatically name your columns if your csv has headers
#print(df.iloc[:, 4:-1])
print(df)
# Drop all columns with NaN values
df2=df.dropna(axis=1)

X = df2.drop([ "Intensity"], axis=1)   #Feature Matrix

y = df2["Intensity"]                   #Target Variable

#print(X.columns.tolist())

# Select model
model=GradientBoostingRegressor()
model.fit(X, y)
print(model.score(X, y))

# Compute permutation feature importance
perm_importance = permutation_importance(model, X, y, n_repeats=10, random_state=42)

# Get feature names from X data
feature_names = [i for i in X.columns.tolist()]
#print(feature_names)


# Create DataFrame to store results
results_df = pd.DataFrame({'Feature': feature_names,
                           'Importance': perm_importance['importances_mean']})

# Sort features by importance
results_df = results_df.sort_values(by='Importance', ascending=False)
#print(results_df)


# Select top 10 features
top_features = results_df.head(10)
print(top_features)

# Plotting 1
top_features.plot(kind='bar', x='Feature', y='Importance', figsize=(8, 6), legend=None)

# Plotting 2
# Plotting horizontally
top_features.plot(kind='barh', x='Feature', y='Importance', color='red', legend=False)
plt.xlabel('Importance Score')
plt.ylabel('Feature Name')
plt.title('')
plt.show()

