# from transformers import ViTForImageClassification, ViTImageProcessor
# from PIL import Image
# import torch

# # Load the model and processor
# model = ViTForImageClassification.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
# processor = ViTImageProcessor.from_pretrained("marwaALzaabi/plant-disease-detection-vit")

# image = Image.open("images/tomato_spider_mite.jpg").convert("RGB")
# inputs = processor(images=image, return_tensors="pt")

# with torch.no_grad():
#     outputs = model(**inputs)
#     logits = outputs.logits
#     predicted_class_idx = logits.argmax(-1).item()

# labels = model.config.id2label
# predicted_label = labels[predicted_class_idx]
# print(f"Predicted label: {predicted_label}")

# model.py

from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import torch
import io

class PlantDiseaseModel:
    def __init__(self):
        self.model = ViTForImageClassification.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
        self.processor = ViTImageProcessor.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
        self.labels = self.model.config.id2label

    def predict(self, image_bytes: bytes):
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            predicted_class_idx = logits.argmax(-1).item()
        return self.labels[predicted_class_idx]

