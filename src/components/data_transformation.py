import os
import sys
from pandas import DataFrame
import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder,OrdinalEncoder,StandardScaler,RobustScaler
from sklearn.compose import ColumnTransformer
from src.exception import CustomException
from src.logger import logging
from src.utils.main_utils import save_numpy_array_data,save_object,read_yaml_file,write_yaml_file,load_numpy_array_data,drop_columns
from src.entity.artifact_entity import DataIngestionArtifact,DataTransformArtifact,DataValidationArtifact
from src.entity.config_entity import DataValidationConfig,DataIngestionConfig,DataTransformConfig
from src.constants import SCHEMA_FILE_NAME,TARGET_COLUMN
from imblearn.over_sampling import SMOTE




class DataTransformation:
    def __init__(self,data_ingestion_artifact:DataIngestionArtifact,
                 data_validataion_artifact:DataValidationArtifact,
                 data_transformation_config:DataTransformConfig):
        try:
            self.data_ingestion_artifact=data_ingestion_artifact
            self.data_validataion_artifact=data_validataion_artifact
            self.data_transformation_config=data_transformation_config
            self.SCHEMA_CONFIG = read_yaml_file(file_path=SCHEMA_FILE_NAME)

        except Exception as e:
            raise CustomException(e,sys)

    @staticmethod
    def read_data(file_path:str) ->DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise CustomException(e,sys)

    def get_data_transformer_obj(self) ->Pipeline:
        try:
            scale_columns=self.SCHEMA_CONFIG['scale_columns']
            preprocessor=ColumnTransformer(
                transformers=[
                    ('scaler',RobustScaler(),scale_columns)
                ],
                remainder='passthrough'
            )

            return Pipeline(steps=[('preprocessor',preprocessor)])
        
        except Exception as e:
            raise CustomException(e,sys)

    def initiate_data_transformation(self) ->DataTransformArtifact:
        try:
            if not self.data_validataion_artifact.validation_status:
                raise Exception(self.data_validation_artifact.message)
            preprocessor=self.get_data_transformer_obj()

            train_df = DataTransformation.read_data(
                self.data_ingestion_artifact.train_file_path
            )
            test_df = DataTransformation.read_data(
                self.data_ingestion_artifact.test_file_path
            )

            drop_cols=self.SCHEMA_CONFIG['drop_columns']

            input_feature_train_df=train_df.drop(columns=[TARGET_COLUMN])
            target_feature_train_df=train_df[TARGET_COLUMN]
            if drop_cols:
                input_feature_train_df=drop_columns(input_feature_train_df,drop_cols)

            input_feature_test_df=test_df.drop(columns=[TARGET_COLUMN])
            target_feature_test_df=test_df[TARGET_COLUMN]
            if drop_cols:
                input_feature_test_df=drop_columns(input_feature_test_df,drop_cols)

            input_feature_train_arr=preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr=preprocessor.transform(input_feature_test_df)

            smote=SMOTE(random_state=42)
            input_feature_train_final,target_feature_train_final=smote.fit_resample(
                input_feature_train_arr,target_feature_train_df
            )

            train_arr = np.c_[
                input_feature_train_final, np.array(target_feature_train_final)
            ]
            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]            

            save_object(self.data_transformation_config.transformer_obj_path,preprocessor)

            save_numpy_array_data(
                self.data_transformation_config.transformed_train_data_path,
                array=train_arr,
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_data_path,
                array=test_arr,
            )


            return DataTransformArtifact(
                self.data_transformation_config.transformer_obj_path,
                self.data_transformation_config.transformed_train_data_path,
                self.data_transformation_config.transformed_test_data_path
            )
        except Exception as e:
            raise CustomException(e,sys)