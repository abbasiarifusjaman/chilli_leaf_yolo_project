import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from onnx_inference import load_class_names, load_session, normalize_scores, preprocess_image

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = {
    "YOLOv8": {
        "default": "models/yolov8/best.onnx",
        "environment": "CHILLI_YOLOV8_MODEL",
        "classes_environment": "CHILLI_YOLOV8_CLASSES",
    }
}
MAX_IMAGE_BYTES = 8 * 1024 * 1024

app = FastAPI(title="Chilli Leaf Disease Detection", docs_url=None, redoc_url=None)

PAGE = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="theme-color" content="#182d25">
  <title>Chilli Leaf | Disease screening</title>
  <style>
    :root{color-scheme:dark;--bg:#182d25;--panel:#223a30;--panel-2:#2b463a;--text:#f2f4e9;--muted:#b6c2b5;--line:#476154;--accent:#b8d58a;--danger:#f0b6a7}
    *{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font-family:Arial,Helvetica,sans-serif;line-height:1.55}
    main{max-width:1080px;margin:auto;padding:32px 22px 60px}.topline{display:flex;justify-content:space-between;align-items:center;gap:16px;border-bottom:1px solid var(--line);padding-bottom:18px;color:var(--muted);font-size:.9rem}
    .brand{color:var(--text);font-weight:700;letter-spacing:.04em}.status{display:flex;align-items:center;gap:8px}.dot{width:8px;height:8px;border-radius:50%;background:var(--accent)}
    .hero{padding:54px 0 38px;max-width:760px}.eyebrow{text-transform:uppercase;letter-spacing:.16em;font-size:.78rem;color:var(--accent);font-weight:700}.hero h1{font-size:clamp(2.5rem,7vw,5.2rem);line-height:1.02;letter-spacing:-.055em;margin:14px 0 18px;text-wrap:balance}.hero p{color:var(--muted);font-size:1.08rem;max-width:640px;margin:0}
    .workspace{display:grid;grid-template-columns:minmax(0,1fr) minmax(290px,.78fr);gap:18px;align-items:start}.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:24px}.panel h2{font-size:1.1rem;margin:0 0 8px}.hint{margin:0 0 20px;color:var(--muted);font-size:.94rem}
    label{display:block;font-weight:650;margin-bottom:8px}.select,input[type=file]{font:inherit;color:var(--text)}select{width:100%;background:var(--panel-2);border:1px solid var(--line);border-radius:10px;padding:12px;margin-bottom:18px}
    .drop{display:flex;min-height:200px;flex-direction:column;align-items:center;justify-content:center;text-align:center;background:var(--panel-2);border:1px dashed #82947f;border-radius:14px;padding:22px;cursor:pointer}.drop strong{font-size:1.02rem}.drop span{color:var(--muted);font-size:.9rem;margin-top:5px}.drop input{max-width:100%;margin-top:18px}
    button{width:100%;border:0;border-radius:10px;background:var(--accent);color:#1a2c22;font:700 1rem Arial,Helvetica,sans-serif;padding:14px 18px;margin-top:18px;cursor:pointer}button:disabled{opacity:.55;cursor:wait}button:focus-visible,select:focus-visible,input:focus-visible{outline:3px solid var(--text);outline-offset:3px}
    .result{min-height:260px}.empty{height:210px;border:1px dashed var(--line);border-radius:14px;display:grid;place-items:center;text-align:center;color:var(--muted);padding:22px}.preview{width:100%;max-height:280px;object-fit:contain;border-radius:12px;background:#101e18;margin:14px 0}.message{padding:12px 14px;border-radius:10px;background:var(--panel-2);color:var(--muted);margin-top:12px}.message.error{color:var(--danger)}.prediction{font-size:1.55rem;font-weight:750;margin:10px 0 2px}.confidence{color:var(--accent);font-variant-numeric:tabular-nums}.list{list-style:none;padding:0;margin:18px 0 0}.list li{display:flex;justify-content:space-between;gap:12px;border-top:1px solid var(--line);padding:10px 0;color:var(--muted)}.footer{border-top:1px solid var(--line);margin-top:28px;padding-top:18px;color:var(--muted);font-size:.86rem}
    @media(max-width:720px){main{padding:22px 16px 42px}.hero{padding:38px 0 28px}.workspace{grid-template-columns:1fr}.panel{padding:20px}.topline{font-size:.82rem}}
  </style>
</head>
<body>
<main>
  <div class="topline"><span class="brand">CHILLI LEAF / FIELD LAB</span><span class="status"><i class="dot" aria-hidden="true"></i> Screening interface</span></div>
  <header class="hero"><div class="eyebrow">Image-based plant health screening</div><h1>Read the leaf.<br>Support the next step.</h1><p>Upload a chilli leaf image for an AI-assisted classification. Results are a screening aid, not a substitute for agricultural diagnosis.</p></header>
  <div class="workspace">
    <section class="panel" aria-labelledby="upload-title"><h2 id="upload-title">New screening</h2><p class="hint">Choose a clear, well-lit image with the leaf in focus.</p>
      <form id="form"><label for="model">Model</label><select id="model" name="model"><option value="YOLOv8">YOLOv8 classification</option></select>
        <label class="drop" for="image"><strong id="file-name">Select a leaf image</strong><span>JPG, PNG or WebP · up to 8 MB</span><input id="image" name="image" type="file" accept="image/jpeg,image/png,image/webp" required></label>
        <button id="submit" type="submit">Analyze image</button>
      </form>
    </section>
    <section class="panel result" aria-live="polite" aria-atomic="true" aria-labelledby="result-title"><h2 id="result-title">Screening result</h2><div id="output" class="empty">Your result will appear here after analysis.</div></section>
  </div>
  <footer class="footer">AI screening only. Confirm uncertain cases with an agricultural expert.</footer>
</main>
<script>
const form=document.querySelector('#form'),input=document.querySelector('#image'),output=document.querySelector('#output'),button=document.querySelector('#submit');
input.addEventListener('change',()=>{document.querySelector('#file-name').textContent=input.files[0]?.name||'Select a leaf image'});
form.addEventListener('submit',async event=>{event.preventDefault();if(!input.files.length)return;button.disabled=true;button.textContent='Analyzing…';output.className='message';output.textContent='Running image analysis on CPU…';const data=new FormData(form);try{const response=await fetch('/api/predict',{method:'POST',body:data});const result=await response.json();if(!response.ok)throw new Error(result.detail||'Analysis failed.');const title=document.createElement('div');title.className='eyebrow';title.textContent='Most likely class';const prediction=document.createElement('div');prediction.className='prediction';prediction.textContent=result.prediction.replaceAll('_',' ');const confidence=document.createElement('div');confidence.className='confidence';confidence.textContent=`${(result.confidence*100).toFixed(2)}% confidence`;const image=document.createElement('img');image.className='preview';image.alt='Uploaded chilli leaf';image.src=result.image;const list=document.createElement('ul');list.className='list';for(const item of result.top_predictions){const row=document.createElement('li'),name=document.createElement('span'),score=document.createElement('strong');name.textContent=item.class_name.replaceAll('_',' ');score.textContent=`${(item.confidence*100).toFixed(1)}%`;row.append(name,score);list.append(row)}output.className='';output.replaceChildren(title,image,prediction,confidence,list)}catch(error){output.className='message error';output.textContent=error.message}finally{button.disabled=false;button.textContent='Analyze image'}});
</script>
</body>
</html>'''


def get_model_files(model_name: str) -> tuple[Path, Path] | None:
    config = MODEL_CONFIG[model_name]
    configured = os.getenv(config["environment"]) or os.getenv("CHILLI_MODEL")
    model_path = Path(configured or config["default"]).expanduser()
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.is_file():
        return None

    classes_configured = os.getenv(config["classes_environment"])
    classes_path = Path(classes_configured).expanduser() if classes_configured else model_path.with_suffix(".classes.json")
    if not classes_path.is_absolute():
        classes_path = PROJECT_ROOT / classes_path
    return model_path, classes_path


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    return HTMLResponse(PAGE)


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/models")
def models() -> dict[str, list[dict[str, str | bool]]]:
    available = []
    for name in MODEL_CONFIG:
        model_files = get_model_files(name)
        ready = model_files is not None and model_files[1].is_file()
        available.append({"name": name, "available": ready})
    return {"models": available}


@app.post("/api/predict")
def predict(model: str = Form("YOLOv8"), image: UploadFile = File(...)) -> dict:
    if model not in MODEL_CONFIG:
        raise HTTPException(status_code=400, detail="Unsupported model selection.")
    if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status_code=415, detail="Upload a JPG, PNG, or WebP image.")

    raw = image.file.read(MAX_IMAGE_BYTES + 1)
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="Image must be 8 MB or smaller.")
    try:
        source = Image.open(io.BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid image.") from None

    model_files = get_model_files(model)
    if model_files is None:
        raise HTTPException(
            status_code=503,
            detail="No deployable ONNX model is configured. Export a trained YOLOv8 classification checkpoint to models/yolov8/best.onnx.",
        )
    model_path, classes_path = model_files
    if not classes_path.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"Class metadata is missing. Add {classes_path.name} beside the ONNX model or set CHILLI_YOLOV8_CLASSES.",
        )

    try:
        session = load_session(str(model_path))
        input_meta = session.get_inputs()[0]
        tensor = preprocess_image(source, input_meta.shape)
        raw_scores = session.run(None, {input_meta.name: tensor})[0]
        scores = normalize_scores(raw_scores)
        class_names = load_class_names(classes_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"ONNX model inference failed: {exc}") from None

    if len(scores) != len(class_names):
        raise HTTPException(status_code=422, detail="The ONNX model output does not match its class metadata.")
    indices = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)[:5]
    predictions = [
        {"class_name": class_names[index], "confidence": float(scores[index])}
        for index in indices
    ]

    return {
        "prediction": predictions[0]["class_name"],
        "confidence": predictions[0]["confidence"],
        "top_predictions": predictions,
        "image": "data:image/jpeg;base64," + base64.b64encode(raw).decode("ascii"),
    }
