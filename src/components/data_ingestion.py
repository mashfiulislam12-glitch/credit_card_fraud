import os
import sys
import pandas as pd
from pandas import DataFrame
from sklearn.model_selection import train_test_split
from src.logger import logging
from src.exception import CustomException
from src.entity.config_entity import DataIngestionConfig
from src.entity.artifact_entity import DataIngestionArtifact
from src.utils import read_sql_data


class DataIngestion:
    logging.info('starting data ingestion')
    def __init__(self,data_ingestion_config:DataIngestionConfig):
        self.data_ingestion_config=data_ingestion_config

    def read_data(self) -> DataFrame:

        try:
            logging.info('reading data from database')

            query='SELECT * FROM credit_card_transactions'
            df=read_sql_data(query)

            logging.info('data read successful')

            dir_name=self.data_ingestion_config.freature_store_dir
            os.makedirs(dir_name,exist_ok=True)
            df.to_csv(self.data_ingestion_config.freature_store_file_path,index=False,header=True)

            logging.info('raw data saved to file')
            return df
        except Exception as e:
            logging.error('an error occured in read_data function in data ingestion')
            raise CustomException(e,sys)
    def split_data(self,df:DataFrame) -> DataIngestionArtifact:

        try:
            logging.info('spliting data to train and test part')
            train_data,test_data=train_test_split(
                df,test_size=0.2,stratify=df['class']
            )

            ingest_dir_name=self.data_ingestion_config.ingested_dir
            os.makedirs(ingest_dir_name,exist_ok=True)
            train_data.to_csv(self.data_ingestion_config.train_file_path,index=False,header=True)
            test_data.to_csv(self.data_ingestion_config.test_file_path,index=False,header=True)

            logging.info('train and test data saved to file')
            data_ingestion_artifact=DataIngestionArtifact(
                self.data_ingestion_config.train_file_path,
                self.data_ingestion_config.test_file_path
            )

            return data_ingestion_artifact
        except Exception as e:
            logging.error('an error occured in spliting data in data ingestion')
            raise CustomException(e,sys)

    def initiate_data_ingestion(self) -> DataIngestionArtifact:
        try:
            df=self.read_data()
            data_ingestion_artifact=self.split_data(df)

            return data_ingestion_artifact
            logging.info('data ingestion done')
        except Exception as e:
            logging.error('an error occured in intiating data ingestion')
            raise CustomException(e,sys)