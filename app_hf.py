#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hugging Face Spaces compatible version of Betta Fish Classifier
Optimized for CPU-only inference with Gradio interface
"""
import gradio as gr
import io, json
from pathlib import Path
from typing import List, Tuple, Dict, Any
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image, ImageOps
import numpy as np

# ===== Paths =====
MODEL_DIR = Path(__file__).parent / "models"
CKPT = MODEL_DIR / "best.pt"
TAXONOMY_FILE = MODEL_DIR / "taxonomy_map.json"
CLASS_TO_IDX_JSON = MODEL_DIR / "class_to_idx.json"

# ===== Image utils =====
class LetterboxSquare:
    def __init__(self, size, fill=(0,0,0)): 
        self.size = size
        self.fill = fill
    
    def __call__(self, img):
        w, h = img.size
        s = min(self.size/w, self.size/h)
        nw, nh = max(1, int(round(w*s))), max(1, int(round(h*s)))
        img = img.resize((nw, nh), Image.BICUBIC)
        pw, ph = self.size-nw, self.size-nh
        l, t = pw//2, ph//2
        return ImageOps.expand(img, border=(l, t, pw-l, ph-t), fill=self.fill)

def _open_rgb(image_path_or_pil):
    """Open image from path or PIL Image object"""
    if isinstance(image_path_or_pil, str):
        img = Image.open(image_path_or_pil).convert("RGB")
    else:
        img = image_path_or_pil.convert("RGB")
    
    try: 
        img = ImageOps.exif_transpose(img)
    except Exception: 
        pass
    return img

# ===== Load taxonomy =====
def load_taxonomy():
    taxonomy, map_by_raw, map_by_index = {}, {}, {}
    if TAXONOMY_FILE.exists():
        try:
            data = json.loads(TAXONOMY_FILE.read_text(encoding="utf-8"))
            taxonomy = data.get("taxonomy", {}) or {}
            map_by_raw = data.get("map_by_raw", {}) or {}
            mbi = data.get("map_by_index", {}) or {}
            map_by_index = {int(k): v for k, v in mbi.items()}
        except Exception as e:
            print(f"Warning: Could not load taxonomy: {e}")
            taxonomy, map_by_raw, map_by_index = {}, {}, {}
    return taxonomy, map_by_raw, map_by_index

# ===== Load model =====
def load_model():
    if not CKPT.exists():
        raise FileNotFoundError(f"Model file not found: {CKPT}")
    
    # Force CPU for Hugging Face Spaces
    dev = "cpu"
    print(f"Loading model on device: {dev}")
    
    try:
        # Try loading as TorchScript first
        model = torch.jit.load(str(CKPT), map_location=dev)
        model.eval()
        model_type = "torchscript"
        print("Loaded TorchScript model")
        
        # Get class_to_idx
        class_to_idx = None
        if CLASS_TO_IDX_JSON.exists():
            try:
                class_to_idx = json.loads(CLASS_TO_IDX_JSON.read_text(encoding="utf-8"))
            except Exception:
                pass
        
        # Fallback: estimate from model output
        if not class_to_idx:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, 224, 224)
                out = model(dummy)
                if isinstance(out, (list, tuple)): 
                    out = out[0]
                num_classes = int(out.shape[-1])
                class_to_idx = {f"class_{i}": i for i in range(num_classes)}
        
        img_size = 224
        
    except Exception as e:
        print(f"TorchScript loading failed: {e}")
        print("Trying checkpoint format...")
        
        # Load as checkpoint
        ckpt = torch.load(str(CKPT), map_location=dev)
        model_type = "checkpoint"
        
        # Extract state_dict
        if isinstance(ckpt, dict) and ("model" in ckpt or "state_dict" in ckpt):
            sd = ckpt.get("model") or ckpt.get("state_dict")
        else:
            sd = ckpt
        
        # Remove 'module.' prefix if present
        if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
            sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
        
        # Get class_to_idx
        class_to_idx = None
        if isinstance(ckpt, dict) and "class_to_idx" in ckpt:
            class_to_idx = ckpt["class_to_idx"]
        elif CLASS_TO_IDX_JSON.exists():
            try:
                class_to_idx = json.loads(CLASS_TO_IDX_JSON.read_text(encoding="utf-8"))
            except Exception:
                pass
        
        if not class_to_idx:
            if "fc.weight" in sd:
                n = sd["fc.weight"].shape[0]
                class_to_idx = {f"class_{i}": i for i in range(n)}
            else:
                raise RuntimeError("Cannot determine class_to_idx")
        
        img_size = int(ckpt.get("img_size", 224)) if isinstance(ckpt, dict) else 224
        
        # Create model architecture
        model = resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
        
        # Load weights
        try:
            model.load_state_dict(sd, strict=True)
        except RuntimeError:
            model.load_state_dict(sd, strict=False)
        
        model.eval()
    
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    
    # Image transforms
    tf = transforms.Compose([
        LetterboxSquare(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    
    return {
        "type": model_type,
        "model": model,
        "tf": tf,
        "idx_to_class": idx_to_class,
        "class_to_idx": class_to_idx,
        "dev": dev,
        "img_size": img_size
    }

# ===== Initialize model =====
print("Loading taxonomy...")
taxonomy, map_by_raw, map_by_index = load_taxonomy()

print("Loading model...")
bundle = load_model()
model = bundle["model"]
tf = bundle["tf"]
idx_to_class = bundle["idx_to_class"]
class_to_idx = bundle["class_to_idx"]
dev = bundle["dev"]

print(f"Model loaded successfully! Classes: {len(class_to_idx)}")

def to_display(ix: int):
    """Convert class index to display format"""
    raw = idx_to_class[ix]
    code = map_by_index.get(ix) or map_by_raw.get(raw)
    if code and code in taxonomy:
        return {"code": code, "name": taxonomy[code], "raw": raw}
    return {"code": None, "name": raw, "raw": raw}

@torch.no_grad()
def predict_image(image: Image.Image, topk: int = 3, threshold: float = 0.90):
    """Predict Betta fish species from PIL Image"""
    try:
        # Preprocess image
        img_rgb = _open_rgb(image)
        x = tf(img_rgb).unsqueeze(0)
        
        # Inference
        out = model(x)
        if isinstance(out, (list, tuple)): 
            out = out[0]
        
        # Get probabilities and top-k
        p = torch.softmax(out, dim=1)[0]
        k = min(topk, p.numel())
        probs, idxs = torch.topk(p, k=k)
        
        # Format results
        results = []
        for pr, ix in zip(probs.tolist(), idxs.tolist()):
            disp = to_display(int(ix))
            results.append({
                "class_idx": int(ix),
                "raw_class_name": disp["raw"],
                "display_code": disp["code"],
                "display_name": disp["name"],
                "prob": float(pr)
            })
        
        # Determine final prediction
        top1 = results[0]
        is_confident = top1["prob"] >= threshold
        
        if is_confident:
            final_label = {
                "code": top1["display_code"],
                "name": top1["display_name"],
                "reason": "high_confidence"
            }
        else:
            final_label = {
                "code": "OTHER",
                "name": taxonomy.get("OTHER", "อื่นๆ / ไม่แน่ใจ"),
                "reason": "below_threshold"
            }
        
        return {
            "topk": results,
            "top1": top1,
            "is_confident": is_confident,
            "threshold": threshold,
            "final_label": final_label
        }
    
    except Exception as e:
        return {"error": f"Prediction failed: {str(e)}"}

def gradio_predict(image, topk, threshold):
    """Gradio interface function"""
    if image is None:
        return "Please upload an image!", "", ""
    
    result = predict_image(image, topk=int(topk), threshold=float(threshold))
    
    if "error" in result:
        return result["error"], "", ""
    
    # Format output
    final = result["final_label"]
    confidence = result["top1"]["prob"]
    
    # Main result
    main_result = f"🐠 **{final['name']}**\n\n"
    main_result += f"**Confidence:** {confidence:.2%}\n"
    main_result += f"**Reason:** {final['reason']}\n"
    
    if final["code"]:
        main_result += f"**Code:** {final['code']}\n"
    
    # Top predictions table
    top_preds = "## Top Predictions:\n\n"
    top_preds += "| Rank | Species | Code | Confidence |\n"
    top_preds += "|------|---------|------|------------|\n"
    
    for i, pred in enumerate(result["topk"], 1):
        name = pred["display_name"] or pred["raw_class_name"]
        code = pred["display_code"] or "-"
        conf = pred["prob"]
        top_preds += f"| {i} | {name} | {code} | {conf:.2%} |\n"
    
    # Technical info
    tech_info = f"**Model Type:** {bundle['type']}\n"
    tech_info += f"**Device:** {dev}\n"
    tech_info += f"**Total Classes:** {len(class_to_idx)}\n"
    tech_info += f"**Threshold Used:** {threshold:.2%}\n"
    
    return main_result, top_preds, tech_info

# ===== Gradio Interface =====
def create_interface():
    with gr.Blocks(title="🐠 Betta Fish Classifier", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🐠 Betta Fish Species Classifier
        
        Upload an image of a Betta fish to classify its species using deep learning.
        
        **Features:**
        - Real-time species classification
        - Confidence scoring with threshold
        - Top-K predictions
        - Scientific taxonomy support
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(
                    type="pil",
                    label="Upload Betta Fish Image",
                    height=400
                )
                
                with gr.Row():
                    topk_slider = gr.Slider(
                        minimum=1, maximum=10, value=3, step=1,
                        label="Top-K Predictions"
                    )
                    threshold_slider = gr.Slider(
                        minimum=0.0, maximum=1.0, value=0.90, step=0.05,
                        label="Confidence Threshold"
                    )
                
                predict_btn = gr.Button("🔍 Classify Fish", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                result_output = gr.Markdown(label="Classification Result")
                
                with gr.Accordion("📊 Detailed Predictions", open=False):
                    predictions_output = gr.Markdown()
                
                with gr.Accordion("🔧 Technical Info", open=False):
                    tech_output = gr.Markdown()
        
        # Examples
        gr.Markdown("## 📸 Example Images")
        gr.Examples(
            examples=[
                ["test_betta_fish.jpg", 3, 0.90],
            ] if Path("test_betta_fish.jpg").exists() else [],
            inputs=[image_input, topk_slider, threshold_slider],
            outputs=[result_output, predictions_output, tech_output],
            fn=gradio_predict,
            cache_examples=False
        )
        
        # Event handlers
        predict_btn.click(
            fn=gradio_predict,
            inputs=[image_input, topk_slider, threshold_slider],
            outputs=[result_output, predictions_output, tech_output]
        )
        
        # Auto-predict on image upload
        image_input.change(
            fn=gradio_predict,
            inputs=[image_input, topk_slider, threshold_slider],
            outputs=[result_output, predictions_output, tech_output]
        )
        
        gr.Markdown("""
        ---
        **Model Information:**
        - Architecture: ResNet-50
        - Framework: PyTorch
        - Input Size: 224×224 pixels
        - Deployment: Hugging Face Spaces
        
        Built with ❤️ for Betta fish enthusiasts and researchers.
        """)
    
    return demo

if __name__ == "__main__":
    demo = create_interface()
    demo.launch()
