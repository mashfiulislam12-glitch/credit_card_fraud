import os
TARGET_COLUMN='class'
SCHEMA_FILE_NAME:str=os.path.join('config','schema.yaml')

DATA_ARTIFACT_DIR:str='artifact'

DATA_INGESTION_DIR:str='data_ingestion'
DATA_FEATURE_STORE_DIR:str='feature_store'
DATA_INGSTION_INGESTED_DIR:str='ingested'
DATA_FEATURE_STORE_FILE_NAME:str='data.csv'
DATA_INGSTION_INGESTED_TRAIN_FILE_NAME:str='train_data.csv'
DATA_INGSTION_INGESTED_TEST_FILE_NAME:str='test_data.csv'


DATA_VALIDATION_DIR:str='data_validation'
DATA_VALIDATION_DRIFT_REPORT_DIR:str='drift_report'
DATA_VALIDATION_DRIFT_REPORT_FILE_NAME:str='reoprt.yaml'

DATA_TRANSFORMATION_DIR:str='data_transformation'
DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR:str='transformed'
DATA_TRANSFORMATION_OBJECT_DIR:str='transformed_obj'
DATA_TRANSFORMATION_OBJECT_FILE_NAME:str='transformer.pkl'


MODEL_TRAINER_DIR:str='model_trainer'
MODEL_TRAINER_TRAINED_MODEL_DIR:str='trained_model'
MODEL_TRAINER_TRAINED_MODEL_FILE_NAME:str='model.pkl'
MODEL_TRAINER_EXPECTED_SCORE:int=0.6
MODEL_TRAINER_MODEL_CONFIG_FILE_PATH:str=os.path.join('config','model.yaml')