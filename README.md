# 🐠 Betta Fish Classifier

A deep learning model for classifying Betta fish species using PyTorch and FastAPI.

## 🚀 Features

- **Real-time Classification**: Classify Betta fish images with confidence scores
- **Batch Processing**: Process multiple images at once
- **Taxonomy Support**: Detailed species information with scientific names
- **REST API**: Easy integration with web applications
- **GPU Accelerated**: Optimized for both CPU and GPU inference

## 🔧 API Endpoints

### Health Check
```
GET /
```

### Single Image Prediction
```
POST /predict
- file: Image file (JPG, PNG)
- topk: Number of top predictions (default: 3)
- threshold: Confidence threshold (default: 0.90)
```

### Batch Prediction
```
POST /predict/batch
- files: Multiple image files
- topk: Number of top predictions (default: 3)
- threshold: Confidence threshold (default: 0.90)
```

### Model Metadata
```
GET /meta
```

## 📊 Model Information

- **Architecture**: ResNet-50
- **Input Size**: 224x224 pixels
- **Classes**: Multiple Betta fish species
- **Framework**: PyTorch + TorchScript support

## 🎯 Usage Example

```python
import requests

# Single image prediction
with open('betta_fish.jpg', 'rb') as f:
    response = requests.post('https://your-space.hf.space/predict', 
                           files={'file': f})
    result = response.json()
    print(f"Predicted: {result['final_label']['name']}")
```

## 🏗️ Technical Details

- **Backend**: FastAPI
- **ML Framework**: PyTorch
- **Image Processing**: PIL + torchvision
- **Deployment**: Hugging Face Spaces

---

Built with ❤️ for Betta fish enthusiasts and researchers.
