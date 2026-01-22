#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar 29 22:07:52 2024

@author: souviksmacbook2
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
from sklearn.model_selection import learning_curve
from sklearn.model_selection import ShuffleSplit
import shap

df = pd.read_csv('./Single_Intensity_alldata.csv') # this will automatically name your columns if your csv has headers
#print(df.iloc[:, 4:-1])
print(df)
# Drop all columns with NaN values
df2=df.dropna(axis=1)

X = df2.drop([ "Intensity"], axis=1)   #Feature Matrix

y = df2["Intensity"]                   #Target Variable

#print(X.columns.tolist())


# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)




# Select best features
selector = SelectKBest(mutual_info_regression, k=20) # selecting k best features
    
X_train = selector.fit_transform(X_train, y_train)
X_test = selector.transform(X_test)
# Get the indices of the selected features
selected_indices = selector.get_support(indices=True)
#print(selected_indices)
# Map selected indices to feature names
selected_features = X.columns[selected_indices]
print("Selected features:")
print(selected_features)


# Normalization/Standardization
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)



# Train your regression model
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Initialize the SHAP explainer with the model's predict function
explainer = shap.Explainer(model, X_train)

# Calculate Shapley values
shap_values = explainer.shap_values(X_test)

# Plot the Shapley values (summary plot)
shap.summary_plot(shap_values, X_test)