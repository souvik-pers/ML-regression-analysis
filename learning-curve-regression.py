#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Mar 24 13:07:38 2024

@author: souviksmacbook2
"""

# link to learn
# https://www.dataquest.io/blog/learning-curves-machine-learning/


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.model_selection import learning_curve
from sklearn.model_selection import ShuffleSplit
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

df = pd.read_csv('./Single_Intensity_alldata.csv') # this will automatically name your columns if your csv has headers
#print(df.iloc[:, 4:-1])
print(df)
# Drop all columns with NaN values
df2=df.dropna(axis=1)

X = df2.drop([ "Intensity"], axis=1)   #Feature Matrix

y = df2["Intensity"]                   #Target Variable

#print(X.columns.tolist())

# Perform feature selection
k_best = SelectKBest(score_func=mutual_info_regression, k=20)  # Select top k features
X_selected = k_best.fit_transform(X, y)


# Select model
model=GradientBoostingRegressor()

# Create CV training and test scores for various training set sizes
train_sizes, train_scores, test_scores = learning_curve(
    model, X_selected, y, cv=10, n_jobs=-1, train_sizes=np.linspace(0.1, 1.0, 10))

# Calculate mean and standard deviation for training and test scores
train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
test_mean = np.mean(test_scores, axis=1)
test_std = np.std(test_scores, axis=1)

# Plot learning curve
plt.figure(figsize=(10, 6))
plt.fill_between(train_sizes, train_mean - train_std,
                 train_mean + train_std, alpha=0.1,
                 color="r")
plt.fill_between(train_sizes, test_mean - test_std,
                 test_mean + test_std, alpha=0.1, color="g")
plt.plot(train_sizes, train_mean, 'o-', color="r",
         label="Training score")
plt.plot(train_sizes, test_mean, 'o-', color="g",
         label="Cross-validation score")

# Add labels, title, and legend
plt.xlabel("Training examples")
plt.ylabel("Score")
plt.title("Learning Curve ()")
plt.legend(loc="best")
plt.grid()
plt.show()

