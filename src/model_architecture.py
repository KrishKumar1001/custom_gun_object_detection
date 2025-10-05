import torch
from torch.optim import Adam
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm
from src.logger import get_logger
from src.custom_exception import CustomException

logger = get_logger(__name__)

class FasterRCNNModel:
    def __init__(self, num_classes, device):
        self.num_classes = num_classes
        self.device = device
        self.optimizer = None
        self.model = self.create_model().to(self.device)
        logger.info("Model Architecture Initialized")


    def create_model(self):
        try:
            logger.info("Creating Faster R-CNN model with ResNet-50 backbone")
            model = fasterrcnn_resnet50_fpn(pretrained=True)
            in_features = model.roi_heads.box_predictor.cls_score.in_features
            model.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
            return model
        except Exception as e:
            logger.error(f"Error creating model: {e}")
            raise CustomException(f"Failed to create model: {e}")    
        

    def compile(self, lr=1e-4):
        try:
            logger.info(f"Compiling model with learning rate: {lr}")
            self.optimizer = Adam(self.model.parameters(), lr=lr)
        except Exception as e:
            logger.error(f"Error compiling model: {e}")
            raise CustomException(f"Failed to compile model: {e}")    
        

    def train(self, train_loader, num_epochs=10):
        try:
            logger.info(f"Starting training for {num_epochs} epochs")
            self.model.train()
            for epoch in range(num_epochs):
                total_loss = 0.0
                for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}"):
                    images = [image.to(self.device) for image in images]
                    targets = [{k:v.to(self.device) for k, v in t.items()} for t in targets]

                    loss_dict = self.model(images, targets)
                    loss = sum(loss for loss in loss_dict.values())

                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()

                    total_loss += loss.item()

                avg_loss = total_loss / len(train_loader)
                logger.info(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")
            logger.info("Training completed")
        except Exception as e:
            logger.error(f"Error during training: {e}")
            raise CustomException(f"Failed during training: {e}")    