import os
from dataclasses import dataclass
from src.constants import *

@dataclass
class TrainingPipelineConfig:
    artifact_dir:str=DATA_ARTIFACT_DIR



@dataclass
class DataIngestionConfig:
    data_ingestion_dir:str=os.path.join(DATA_ARTIFACT_DIR,DATA_INGESTION_DIR)
    freature_store_dir:str=os.path.join(data_ingestion_dir,DATA_FEATURE_STORE_DIR)
    ingested_dir:str=os.path.join(data_ingestion_dir,DATA_INGSTION_INGESTED_DIR)
    freature_store_file_path:str=os.path.join(freature_store_dir,DATA_FEATURE_STORE_FILE_NAME)
    train_file_path:str=os.path.join(ingested_dir,DATA_INGSTION_INGESTED_TRAIN_FILE_NAME)
    test_file_path:str=os.path.join(ingested_dir,DATA_INGSTION_INGESTED_TEST_FILE_NAME)


@dataclass
class DataValidationConfig:
    data_validation_dir:str=os.path.join(DATA_ARTIFACT_DIR,DATA_VALIDATION_DIR)
    drift_report_file_name:str=os.path.join(data_validation_dir,DATA_VALIDATION_DRIFT_REPORT_DIR,DATA_VALIDATION_DRIFT_REPORT_FILE_NAME)


@dataclass
class DataTransformConfig:
    data_transform_dir:str=os.path.join(DATA_ARTIFACT_DIR,DATA_TRANSFORMATION_DIR)
    transformed_train_data_path:str=os.path.join(data_transform_dir,DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,DATA_INGSTION_INGESTED_TRAIN_FILE_NAME.replace('csv','npy'))
    transformed_test_data_path:str=os.path.join(data_transform_dir,DATA_TRANSFORMATION_TRANSFORMED_DATA_DIR,DATA_INGSTION_INGESTED_TEST_FILE_NAME.replace('csv','npy'))
    transformer_obj_path:str=os.path.join(data_transform_dir,DATA_TRANSFORMATION_OBJECT_DIR,DATA_TRANSFORMATION_OBJECT_FILE_NAME)


@dataclass
class ModelTrainerConfig:
    model_trainer_dir:str=os.path.join(DATA_ARTIFACT_DIR,MODEL_TRAINER_DIR)
    trained_model_file_path:str=os.path.join(model_trainer_dir,MODEL_TRAINER_TRAINED_MODEL_DIR,MODEL_TRAINER_TRAINED_MODEL_FILE_NAME)
    expected_f1_score:str=MODEL_TRAINER_EXPECTED_SCORE
    model_config_file_path:str=MODEL_TRAINER_MODEL_CONFIG_FILE_PATH
    