#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Mar  8 01:26:43 2024

@author: souviksmacbook2
"""

import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
#from sklearn.linear_model import LogisticRegression
#from sklearn.svm import SVC
#from sklearn.ensemble import RandomForestClassifier
#from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression
#from sklearn.metrics import accuracy_score
from sklearn.metrics import mean_squared_error, r2_score

import pandas as pd


from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import xgboost as xgb


# Set the number of iterations of train-test split
num_iterations = 10


df = pd.read_csv('./Single_Intensity_alldata.csv') # this will automatically name your columns if your csv has headers
#print(df.iloc[:, 4:-1])
print(df)


# Drop all columns with NaN values
df2=df.dropna(axis=1)

X = df2.drop([ "Intensity"], axis=1)   #Feature Matrix

y = df2["Intensity"]                   #Target Variable



# Initialize the models with hyperparameters
models = {
    'Gradient Boosting': {
        'model': GradientBoostingRegressor(),
        'params': {
            'n_estimators': [100, 200, 300],
            'learning_rate': [0.1, 0.01, 0.001],
            'max_depth': [3, 4, 5],
            #'min_samples_split': [2, 5, 10],
            #'min_samples_leaf': [1, 2, 4]
        }
    },
    
    'Random Forest': {
        'model': RandomForestRegressor(),
        'params': {
            'n_estimators': [50, 100, 200],
            'max_depth': [None, 5, 10],
            #'min_samples_split': [2, 5, 10],
            #'min_samples_leaf': [1, 2, 4]
            
        }
    },
    
    'XGBoost': {
        'model': xgb.XGBRegressor(),
        'params': {
            'n_estimators': [100, 200, 300],
            'max_depth': [3, 4, 5],
            'learning_rate': [0.1, 0.01, 0.001],
            'subsample': [0.8, 0.9, 1.0],
            'colsample_bytree': [0.8, 0.9, 1.0]
            
        }
    },
    
}

# Initialize lists to store accuracy scores
# R2
accuracies_test = {model_name: [] for model_name in models}
accuracies_train = {model_name: [] for model_name in models}
# MSE
accuracies_test1 = {model_name: [] for model_name in models}
accuracies_train1 = {model_name: [] for model_name in models}

features_names =[]
iter_num=0
# Perform multiple iterations
for _ in range(num_iterations):
    iter_num+=1
    print('iteration num =', iter_num)
    # Split the dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=None)

    # Feature scoring
    #selector = SelectKBest(f_regression, k=10) # selecting k best features
    selector = SelectKBest(mutual_info_regression, k=50) # selecting k best features
    
    X_train = selector.fit_transform(X_train, y_train)
    X_test = selector.transform(X_test)
    
    
    

    # Normalization/Standardization
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Train and optimize models
    for model_name, model_info in models.items():
        model = model_info['model']
        params = model_info['params']

        # Perform grid search cross-validation for hyperparameter optimization
        grid_search = GridSearchCV(model, params, cv=5)
        grid_search.fit(X_train, y_train)

        # Get the best model and make predictions
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(X_test)          #TEST SET
        predict_train = best_model.predict(X_train)  #TRAIN SET

        # Evaluate accuracy and store it
          #TEST SET
        accuracy_test = r2_score(y_test, y_pred)
        accuracies_test[model_name].append(accuracy_test)
        
        accuracy_test_MSE = mean_squared_error(y_test, y_pred)
        accuracies_test1[model_name].append(accuracy_test_MSE)
        
          #TRAIN SET
        accuracy_train = r2_score(y_train, predict_train)
        accuracies_train[model_name].append(accuracy_train)
        
        accuracy_train_MSE = mean_squared_error(y_train, predict_train)
        accuracies_train1[model_name].append(accuracy_train_MSE)
        

# Calculate the average accuracy for each model
##################### R2 ###############################################################################
average_accuracies_test = {model_name: np.mean(acc) for model_name, acc in accuracies_test.items()}

average_accuracies_train = {model_name: np.mean(acc) for model_name, acc in accuracies_train.items()}

# Print the average accuracy of each model
for model_name, avg_accuracy in average_accuracies_test.items():
    print(f"{model_name} average R2_test:", avg_accuracy)
print()
for model_name, avg_accuracy in average_accuracies_train.items():
    print(f"{model_name} average R2_train:", avg_accuracy)


print()
#################### MSE ################################################################################
average_accuracies_test = {model_name: np.mean(acc) for model_name, acc in accuracies_test1.items()}

average_accuracies_train = {model_name: np.mean(acc) for model_name, acc in accuracies_train1.items()}
for model_name, avg_accuracy in average_accuracies_test.items():
    print(f"{model_name} average MSE_test:", avg_accuracy)
print()
for model_name, avg_accuracy in average_accuracies_train.items():
    print(f"{model_name} average MSE_train:", avg_accuracy)


