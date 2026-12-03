import os 
import sys
import json
import pandas as pd
from src.exception import CustomException
from src.logger import logging
from pandas import DataFrame
from src.utils.main_utils import read_yaml_file,write_yaml_file
from src.constants import *
from src.entity.config_entity import DataValidationConfig
from src.entity.artifact_entity import DataValidationArtifact, DataIngestionArtifact
from evidently import Report
from evidently.presets import DataDriftPreset


class DataValidation:
    def __init__(self,data_ingestion_artifact:DataIngestionArtifact,data_validation_config:DataValidationConfig):
        self.data_ingestion_artifact=data_ingestion_artifact
        self.data_validation_config=DataValidationConfig
        self.schema_file=read_yaml_file(SCHEMA_FILE_NAME)

    def validate_number_of_columns(self,df:DataFrame):
        try:
            status=(len(df.columns)==len(self.schema_file['columns']))
            return status
        except Exception as e:
            raise CustomException(e,sys)

    def is_column_exist(self,df:DataFrame):
        try:
            dataframe_columns=df.columns
            missing_num_cols=[]
            missing_cat_cols=[]

            for column in self.schema_file['numerical_columns']:
                if column not in dataframe_columns:
                    missing_num_cols.append(column)
            if len(missing_num_cols)>0:
                logging.info(f'missing num column in : {missing_num_cols}')


            for column in self.schema_file['categorical_columns']:
                if column not in dataframe_columns:
                    missing_cat_cols.append(column)
            if len(missing_cat_cols)>0:
                logging.info(f'missing num column in : {missing_cat_cols}')

            return False if len(missing_cat_cols)>0 or len(missing_num_cols)>0 else True

        except Exception as e:
            raise CustomException(e,sys)


    @staticmethod
    def read_data(file_path) -> DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
                    raise CustomException(e,sys)




    def detect_dataset_drift(self, reference_df: DataFrame, current_df: DataFrame) -> bool:
        try:
            data_drift_report = Report([DataDriftPreset()])
            snapshot = data_drift_report.run(current_data=current_df, reference_data=reference_df)

            json_report = json.loads(snapshot.json())
            write_yaml_file(
                file_path=self.data_validation_config.drift_report_file_name,
                content=json_report,
            )

            n_features = 0
            n_drifted_features = 0
            drift_status = False

            for metric in json_report.get("metrics", []):
                if metric.get("metric_name", "").startswith("DriftedColumnsCount"):
                    value = metric.get("value", {})
                    n_drifted_features = int(value.get("count", 0))
                    share = float(value.get("share", 0.0))
                    # DataDriftPreset defaults to dataset drift when >= 50% (0.5) of columns drift
                    drift_status = share >= 0.5
                    n_features = len(reference_df.columns)
                    break

            logging.info(f"{n_drifted_features}/{n_features} drift detected.")
            return drift_status

        except Exception as e:
            raise CustomException(e, sys) from e


    def initiate_data_valiation(self):
        try:
            validation_error_msg=''
            train_df,test_df=(self.read_data(file_path=self.data_ingestion_artifact.train_file_path),
                              self.read_data(file_path=self.data_ingestion_artifact.test_file_path))

            status=self.validate_number_of_columns(train_df)
            logging.info(f"All required columns present in training dataframe: {status}")
            if not status:
                validation_error_msg += "Columns are missing in training dataframe."

            status = self.validate_number_of_columns(df=test_df)
            logging.info(f"All required columns present in testing dataframe: {status}")
            if not status:
                validation_error_msg += "Columns are missing in test dataframe."

            status = self.is_column_exist(df=train_df)
            if not status:
                validation_error_msg += "Columns are missing in training dataframe."

            status = self.is_column_exist(df=test_df)
            if not status:
                validation_error_msg += "Columns are missing in test dataframe."

            validation_status = len(validation_error_msg) == 0

            if validation_status:
                drift_status = self.detect_dataset_drift(reference_df=train_df, current_df=test_df)
                if drift_status:
                    logging.info("Drift detected.")
                    validation_error_msg = "Drift detected"
                else:
                    logging.info("Drift not detected")
                    validation_error_msg = "Drift not detected"
            else:
                logging.info(f"Validation_error: {validation_error_msg}")

            data_validation_artifact = DataValidationArtifact(
            validation_status=validation_status,
            message=validation_error_msg,
            drift_report_file_path=self.data_validation_config.drift_report_file_name,
        )

            logging.info(f"Data validation artifact: {data_validation_artifact}")
            return data_validation_artifact

        except Exception as e:
            raise CustomException(e, sys) from e