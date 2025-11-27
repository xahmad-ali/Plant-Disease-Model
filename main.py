# from fastapi import FastAPI, File, UploadFile
# from fastapi.middleware.cors import CORSMiddleware
# from transformers import ViTForImageClassification, ViTImageProcessor
# from PIL import Image
# import torch
# import io

# app = FastAPI()

# # Allow CORS from your frontend origin
# app.add_middleware(
#     CORSMiddleware,
#     allow_origins=["*"],  # Replace "*" with "http://localhost:3000" for stricter control
#     allow_credentials=True,
#     allow_methods=["*"],
#     allow_headers=["*"],
# )

# # Load model and processor
# model = ViTForImageClassification.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
# processor = ViTImageProcessor.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
# labels = model.config.id2label

# @app.post("/predict")
# async def predict(file: UploadFile = File(...)):
#     try:
#         image_bytes = await file.read()
#         image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
#         inputs = processor(images=image, return_tensors="pt")
#         with torch.no_grad():
#             outputs = model(**inputs)
#             logits = outputs.logits
#             predicted_class_idx = logits.argmax(-1).item()
#             label = labels[predicted_class_idx]
#         return {"predicted_label": label}
#     except Exception as e:
#         return {"error": str(e)}

# #uvicorn main_2:app --reload


from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from transformers import ViTForImageClassification, ViTImageProcessor
from PIL import Image
import torch
import io
import os

app = FastAPI(title="Plant Disease Detection API", version="1.0.0")

# Allow CORS from your frontend origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model and processor
print("Loading model and processor...")
model = ViTForImageClassification.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
processor = ViTImageProcessor.from_pretrained("marwaALzaabi/plant-disease-detection-vit")
labels = model.config.id2label
print("Model loaded successfully!")

@app.get("/")
async def root():
    return {
        "message": "Plant Disease Detection API", 
        "status": "active",
        "model": "marwaALzaabi/plant-disease-detection-vit"
    }

@app.get("/health")
async def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # Validate file type
        if not file.content_type.startswith('image/'):
            return {"error": "File must be an image"}
        
        # Read and process image
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        
        # Make prediction
        inputs = processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            predicted_class_idx = logits.argmax(-1).item()
            confidence = torch.nn.functional.softmax(logits, dim=-1)[0][predicted_class_idx].item()
            label = labels[predicted_class_idx]
        
        return {
            "predicted_label": label,
            "confidence": round(confidence, 4),
            "status": "success"
        }
    except Exception as e:
        return {"error": str(e), "status": "error"}

# This will be used by Render
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)