import os
import sys
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from typing import Any
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier,AdaBoostClassifier,GradientBoostingClassifier
from xgboost import XGBClassifier
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score,precision_score,recall_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_score

from src.exception import CustomException
from src.logger import logging
from src.entity.config_entity import ModelTrainerConfig
from src.entity.artifact_entity import ModelTrainerArtifact,DataTransformArtifact,ClassificationMetricArtifact
from src.utils.main_utils import *


class Model_trainer:
    def __init__(self,data_transform_artifact:DataTransformArtifact,
                 model_trainer_config:ModelTrainerConfig):
        try:
            self.data_transform_artifact=data_transform_artifact
            self.model_trainer_config=model_trainer_config
        except Exception as e:
            raise CustomException(e,sys)

    def get_models(self) -> dict:
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Random Forest": RandomForestClassifier(),
            "XGBoost": XGBClassifier(eval_metric="logloss"),   
        }


    def get_best_of_best_3(self,models,
                       X_train:np.ndarray,
                       y_train:np.ndarray)->tuple[str, dict[str, Any], BaseEstimator]:
        models=pd.DataFrame(list(models.items()),columns=['name','model'])
        param_models=get_model_configs()
        cv = StratifiedKFold(
                n_splits=5,
                shuffle=True,
                random_state=42
            )
        results,best_models=[],{}
        for name, config in param_models.items():
            estimator = config["model"]
            grid = config["params"]
            if name in models['name'].values:
                gs=GridSearchCV(estimator=estimator,scoring='f1',
                                param_grid=grid,cv=cv,n_jobs=-1)
                gs.fit(X_train,y_train)
                best_models[name]=gs.best_estimator_
                results.append({'model':name,'score':gs.best_score_,'best_params':gs.best_params_})
        results_df = pd.DataFrame(results).sort_values("score", ascending=False).reset_index(drop=True)
        top = results_df.iloc[0]
        return top["model"], top["best_params"], best_models[top["model"]]

    def initiate_model_training(self)->ModelTrainerArtifact:
        try:
            models=self.get_models()

            train_data=load_numpy_array_data(self.data_transform_artifact.transformed_train_file_path)
            test_data=load_numpy_array_data(self.data_transform_artifact.transformed_test_file_path)
            X_train,y_train,X_test,y_test=train_data[:,:-1],train_data[:,-1].astype(int),test_data[:,:-1],test_data[:,-1].astype(int)


            model,params,best_model=self.get_best_of_best_3(models,X_train,y_train)

            y_pred = best_model.predict(X_test)
            test_f1 = f1_score(y_test, y_pred, zero_division=0)
            test_precision = precision_score(y_test, y_pred, zero_division=0)
            test_recall = recall_score(y_test, y_pred, zero_division=0)
            model_path = self.model_trainer_config.trained_model_file_path
            save_object(model_path, best_model)
            metrics=ClassificationMetricArtifact(test_f1,test_precision,test_recall)

            return ModelTrainerArtifact(
                trained_model_file_path=model_path,
                metric_artifact=metrics
            )
        except Exception as e:
            raise CustomException(e,sys)
