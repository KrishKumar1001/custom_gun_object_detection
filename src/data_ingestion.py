import os
import kagglehub
import shutil
from src.logger import get_logger
from src.custom_exception import CustomException
from config.data_ingestion_config import DATASET_NAME, TARGET_DIR
import zipfile

logger = get_logger(__name__)

class DataIngestion:
    def __init__(self, dataset_name: str, target_dir: str):
        self.dataset_name = dataset_name
        self.target_dir = target_dir
    
    def create_raw_dir(self):
        raw_dir = os.path.join(self.target_dir, "raw")
        if not os.path.exists(raw_dir):
            try:
                os.makedirs(raw_dir)
                logger.info(f"Created raw directory at {raw_dir}")
            except Exception as e:
                logger.error(f"Error creating raw directory: {e}")
                raise CustomException(f"Failed to create raw directory: {e}")
        return raw_dir
    
    def extract_images_and_labels(self, path: str, raw_dir: str):
        try:
            if path.endswith('.zip'):
                logger.info(f"Extracting zip file")
                with zipfile.ZipFile(path, 'r') as zip_ref:
                    zip_ref.extractall(path)

            images_folder = os.path.join(path, 'images')
            labels_folder = os.path.join(path, 'labels')

            if os.path.exists(images_folder):
                shutil.move(images_folder, os.path.join(raw_dir, 'images'))
                logger.info("Images moved successfully")
            else:
                logger.info("Images folder does not exist")

            if os.path.exists(labels_folder):
                shutil.move(labels_folder, os.path.join(raw_dir, 'labels'))
                logger.info("labels moved successfully")
            else:
                logger.info("labels folder does not exist")

        except Exception as e:
            logger.error(f"Error extracting images and labels: {e}")
            raise CustomException(f"Failed to extract images and labels: {e}")
        

    def download_dataset(self, raw_dir: str):
        try:
            logger.info(f"Downloading dataset: {self.dataset_name}")
            path = kagglehub.download_dataset(self.dataset_name)
            logger.info(f"Dataset downloaded to {path}")

            self.extract_images_and_labels(path, raw_dir)
        except Exception as e:
            logger.error(f"Error downloading dataset: {e}")
            raise CustomException(f"Failed to download dataset: {e}")
        

    def run(self):
        try:
            raw_dir = self.create_raw_dir()
            self.download_dataset(raw_dir)
            logger.info("Data ingestion completed successfully")
        except Exception as e:
            logger.error(f"Data ingestion failed: {e}")
            raise CustomException(f"Data ingestion process failed: {e}")
        
if __name__ == "__main__":
    data_ingestion = DataIngestion(dataset_name=DATASET_NAME, target_dir=TARGET_DIR)
    data_ingestion.run()
