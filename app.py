#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import io, json, zipfile
from pathlib import Path
from typing import List

import torch, torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50
from PIL import Image, ImageOps
from fastapi import FastAPI, UploadFile, File, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware

# ===== Paths =====
MODEL_DIR = Path(__file__).parent / "models"
CKPT = MODEL_DIR / "best.pt"              # อาจเป็น TorchScript (.pt แบบ zip) หรือ checkpoint
TAXONOMY_FILE = MODEL_DIR / "taxonomy_map.json"
CLASS_TO_IDX_JSON = MODEL_DIR / "class_to_idx.json"

# ===== Image utils =====
class LetterboxSquare:
    def __init__(self, size, fill=(0,0,0)): self.size=size; self.fill=fill
    def __call__(self, img):
        w,h=img.size; s=min(self.size/w, self.size/h)
        nw,nh=max(1,int(round(w*s))),max(1,int(round(h*s)))
        img=img.resize((nw,nh), Image.BICUBIC)
        pw,ph=self.size-nw, self.size-nh
        l,t=pw//2,ph//2
        return ImageOps.expand(img, border=(l,t,pw-l,ph-t), fill=self.fill)

def _open_rgb(data: bytes):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    try: img = ImageOps.exif_transpose(img)
    except Exception: pass
    return img

# ===== Load taxonomy =====
def load_taxonomy():
    taxonomy, map_by_raw, map_by_index = {}, {}, {}
    if TAXONOMY_FILE.exists():
        try:
            data=json.loads(TAXONOMY_FILE.read_text(encoding="utf-8"))
            taxonomy = data.get("taxonomy", {}) or {}
            map_by_raw = data.get("map_by_raw", {}) or {}
            mbi = data.get("map_by_index", {}) or {}
            map_by_index = {int(k): v for k, v in mbi.items()}
        except Exception:
            taxonomy, map_by_raw, map_by_index = {}, {}, {}
    return taxonomy, map_by_raw, map_by_index

# ===== Load model (รองรับ TorchScript & checkpoint) =====
def load_model():
    if not CKPT.exists():
        raise FileNotFoundError(f"ไม่พบไฟล์โมเดล: {CKPT}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    # ตรวจ zip แล้ว “ยืนยัน” ว่าเป็น TorchScript จริง (ต้องมี data.pkl + constants.pkl ที่ root)
    is_torchscript = False
    try:
        if zipfile.is_zipfile(CKPT):
            with zipfile.ZipFile(CKPT) as z:
                names = set(z.namelist())
            # TorchScript ปกติอยู่ที่ root: data.pkl + constants.pkl + โฟลเดอร์ code/
            if "data.pkl" in names and "constants.pkl" in names:
                is_torchscript = True
    except Exception:
        is_torchscript = False

    if is_torchscript:
        # ---- TorchScript (.pt เป็น zip) ----
        model = torch.jit.load(str(CKPT), map_location=dev)
        model.eval().to(dev)
        img_size = 224

        # class_to_idx จากไฟล์ json ถ้ามี
        class_to_idx = None
        if CLASS_TO_IDX_JSON.exists():
            try:
                class_to_idx = json.loads(CLASS_TO_IDX_JSON.read_text(encoding="utf-8"))
            except Exception:
                class_to_idx = None

        # เดาจำนวนคลาสจาก output shape ถ้าไม่มีไฟล์ json
        if not class_to_idx:
            with torch.no_grad():
                dummy = torch.zeros(1,3,img_size,img_size, device=dev)
                out = model(dummy)
                if isinstance(out, (list, tuple)): out = out[0]
                num_classes = int(out.shape[-1])
            class_to_idx = {f"class_{i}": i for i in range(num_classes)}

        idx_to_class = {v:k for k,v in class_to_idx.items()}
        tf = transforms.Compose([
            LetterboxSquare(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
        ])
        return {"type":"torchscript","model":model,"tf":tf,
                "idx_to_class":idx_to_class,"class_to_idx":class_to_idx,"dev":dev,"img_size":img_size}

    # ---- Checkpoint (torch.save({...})) ----
    ckpt = torch.load(str(CKPT), map_location=dev)

    # state_dict
    if isinstance(ckpt, dict) and ("model" in ckpt or "state_dict" in ckpt):
        sd = ckpt.get("model") or ckpt.get("state_dict")
    else:
        sd = ckpt

    # strip 'module.' prefix
    if isinstance(sd, dict) and any(k.startswith("module.") for k in sd.keys()):
        sd = {k.replace("module.","",1): v for k,v in sd.items()}

    # class_to_idx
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
            raise RuntimeError("เดา class_to_idx ไม่ได้: ไม่มีทั้ง ckpt['class_to_idx'], class_to_idx.json และ fc.weight")

    idx_to_class = {v:k for k,v in class_to_idx.items()}
    img_size = int(ckpt.get("img_size", 224)) if isinstance(ckpt, dict) else 224

    # สร้างสถาปัตย์ + โหลดน้ำหนัก
    model = resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(class_to_idx))
    try:
        model.load_state_dict(sd, strict=True)
    except RuntimeError:
        model.load_state_dict(sd, strict=False)  # อย่างน้อย conv จะเข้าที่
    model.eval().to(dev)

    tf = transforms.Compose([
        LetterboxSquare(img_size),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize((0.485,0.456,0.406),(0.229,0.224,0.225)),
    ])
    return {"type":"checkpoint","model":model,"tf":tf,
            "idx_to_class":idx_to_class,"class_to_idx":class_to_idx,"dev":dev,"img_size":img_size}

# ===== Taxonomy & mapping =====
taxonomy, map_by_raw, map_by_index = load_taxonomy()
bundle = load_model()
model, tf, idx_to_class, class_to_idx, dev = bundle["model"], bundle["tf"], bundle["idx_to_class"], bundle["class_to_idx"], bundle["dev"]

def to_display(ix: int):
    raw = idx_to_class[ix]
    code = map_by_index.get(ix) or map_by_raw.get(raw)
    if code and code in taxonomy:
        return {"code": code, "name": taxonomy[code], "raw": raw}
    return {"code": None, "name": raw, "raw": raw}

@torch.no_grad()
def predict_image_bytes(b: bytes, topk=3):
    img = _open_rgb(b)
    x = tf(img).unsqueeze(0).to(dev)
    out = model(x)
    if isinstance(out, (list, tuple)): out = out[0]
    p = torch.softmax(out, dim=1)[0]
    k = min(topk, p.numel())
    probs, idxs = torch.topk(p, k=k)
    res=[]
    for pr, ix in zip(probs.tolist(), idxs.tolist()):
        disp = to_display(int(ix))
        res.append({
            "class_idx": int(ix),
            "raw_class_name": disp["raw"],
            "display_code": disp["code"],
            "display_name": disp["name"],
            "prob": float(pr)
        })
    return res

# ===== FastAPI =====
app = FastAPI(title="Betta Classifier API")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_credentials=True,
    allow_methods=["*"], allow_headers=["*"],
)

@app.get("/")
def health():
    has_other = "OTHER" in taxonomy
    return {"status":"ok",
            "device": "cuda" if torch.cuda.is_available() else "cpu",
            "model_type": bundle["type"],
            "classes": list(class_to_idx.keys()),
            "has_OTHER": has_other}

@app.get("/meta")
def meta():
    return {"taxonomy": taxonomy, "class_to_idx": class_to_idx}

@app.post("/predict")
async def predict(file: UploadFile=File(...),
                  topk: int = Query(3, ge=1, le=10),
                  threshold: float = Query(0.90, ge=0.0, le=1.0)):
    try:
        data = await file.read()
        if not data: raise HTTPException(400, "ไฟล์ว่าง")
        res = predict_image_bytes(data, topk=topk)
        top1 = res[0]
        is_conf = top1["prob"] >= threshold
        final_label = (
            {"code": top1["display_code"], "name": top1["display_name"], "reason": "high_confidence"}
            if is_conf else
            {"code": "OTHER", "name": taxonomy.get("OTHER","อื่นๆ / ไม่แน่ใจ"), "reason": "below_threshold"}
        )
        return {"topk": res, "top1": top1, "is_confident": is_conf,
                "threshold": threshold, "final_label": final_label}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"prediction error: {e}")

@app.post("/predict/batch")
async def predict_batch(files: List[UploadFile]=File(...),
                        topk: int = Query(3, ge=1, le=10),
                        threshold: float = Query(0.90, ge=0.0, le=1.0)):
    out=[]
    for f in files:
        try:
            data = await f.read()
            if not data:
                out.append({"filename": f.filename, "error":"empty file"})
                continue
            r = predict_image_bytes(data, topk=topk)
            top1 = r[0]; is_conf = top1["prob"] >= threshold
            final_label = (
                {"code": top1["display_code"], "name": top1["display_name"], "reason": "high_confidence"}
                if is_conf else
                {"code": "OTHER", "name": taxonomy.get("OTHER","อื่นๆ / ไม่แน่ใจ"), "reason": "below_threshold"}
            )
            out.append({"filename": f.filename, "topk": r, "top1": top1,
                        "is_confident": is_conf, "final_label": final_label})
        except Exception as e:
            out.append({"filename": f.filename, "error": str(e)})
    return {"results": out, "threshold": threshold}
