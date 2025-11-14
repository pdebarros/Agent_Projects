import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import LassoCV, RidgeCV

from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error
import itertools
from sklearn.model_selection import cross_val_score
from google.adk.tools import ToolContext
import io
import os
from sklearn.preprocessing import StandardScaler

def LASSO_regressor(X_train,X_test,Y_train,Y_test,cv):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    alphas = np.linspace(.0001,100,100)
    lasso = LassoCV(cv=cv,alphas=alphas).fit(X_train, Y_train)
    rmse = np.sqrt(mean_squared_error(Y_test, lasso.predict(X_test)))
    best_alpha = lasso.alpha_
    return rmse, best_alpha, lasso

def Ridge_regressor(X_train,X_test,Y_train,Y_test,cv):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    alphas = np.linspace(.0001,100,100)
    lasso = RidgeCV(cv=cv,alphas=alphas).fit(X_train, Y_train)
    rmse = np.sqrt(mean_squared_error(Y_test, lasso.predict(X_test)))
    best_alpha = lasso.alpha_
    return rmse, best_alpha, lasso

async def linear_Regressor(response:str, tool_context:ToolContext):
    '''
    Finds the best basic Linear Regression model based on the archived data store. Uses cross validated
    Ridge, LASSO and OLS regression and compares the best models.

    input: 
    response (str): The variable provided by the user that the user wants to predict based on the other data
    
    output (str): a dictionary of the form
    {'model_type': Which LR model chosen by the algorithm
    'features_used': Which features belong to the chosen model
    'coefs': the coefficients of the corresponding features
    'intercept': the intercept term
    'best_alpha' (optional): the best alpha if it chooses Ridge or LASSO
    'test_RMSE': the evaluation metric score of the model 
    }
    '''
    # Checking if the data exists and loading it into a df
    data_list = await tool_context.list_artifacts()

    if len(data_list) == 0:
        return "There is no data to regress on."
    else:
        artifact_name = tool_context.state['artifact_name']
    
    data = await tool_context.load_artifact(artifact_name)
    if data.inline_data:
       df = pd.read_csv(io.BytesIO(data.inline_data.data))
    else:
        raise ValueError("Artifact has no inline data")
    
    # Splitting and training
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    X = df.drop(columns=[response])
    Y = df[response]
    X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.1, random_state=42)
    
    results = []
    features = X_train.columns
    for k in range(1, len(features)+1):
        for subset in itertools.combinations(features, k):
            X_subset_train = X_train[list(subset)]
            model = LinearRegression()
        
            scores = cross_val_score(
                model, X_subset_train, y_train, cv=cv, scoring='neg_mean_squared_error'
            )
            mean_rmse = np.sqrt(-scores.mean())
        
            results.append({'features': subset, 'mean_CV_RMSE': mean_rmse})
    
    
    results_df = pd.DataFrame(results).sort_values('mean_CV_RMSE')
    best_features = results_df.iloc[0]['features']

    final_model = LinearRegression()
    final_model.fit(X_train[list(best_features)], y_train)
    
    ols_test_rmse = np.sqrt(mean_squared_error(y_test, final_model.predict(X_test[list(best_features)])))

    #LASSO best model

    lasso_rmse, lasso_alpha, lasso_model = LASSO_regressor(X_train,X_test,y_train,y_test,cv)
    ridge_rmse, ridge_alpha, ridge_model = Ridge_regressor(X_train,X_test,y_train,y_test,cv)
    all_models = [
        {
            'model_type': 'OLS Best-Subset',
            'features_used': list(best_features),
            'coefs': final_model.coef_.tolist(),
            'intercept': float(final_model.intercept_),
            'test_RMSE': float(ols_test_rmse)
        },
        {
            'model_type': 'LASSO',
            'features_used': X_train.columns.tolist(),
            'coefs': lasso_model.coef_.tolist(),
            'intercept': float(lasso_model.intercept_),
            'best_alpha': float(lasso_alpha),
            'test_RMSE': float(lasso_rmse)
        },
        {
            'model_type': 'Ridge',
            'features_used': X_train.columns.tolist(),
            'coefs': ridge_model.coef_.tolist(),
            'intercept': float(ridge_model.intercept_),
            'best_alpha': float(ridge_alpha),
            'test_RMSE': float(ridge_rmse)
        }
    ]
    best_model_summary = min(all_models, key=lambda x: x['test_RMSE'])
    tool_context.state['simple_reg_model_summary'] = f'{best_model_summary}'
    
    return f'{best_model_summary}'




