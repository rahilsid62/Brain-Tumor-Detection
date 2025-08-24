from flask import Flask, render_template, request, send_from_directory
import torch, os, time, importlib.util, importlib.machinery
from torchvision import transforms
from PIL import Image

app = Flask(__name__)
CLASS_LABELS = ['glioma','meningioma','notumor','pituitary']
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

EFF_SCRIPT = 'training_scripts/cbam_efficient.netb0.py'
WEIGHT_FILES = [
    'models/efficientnet_head.pth',
    'models/efficientnet_partial.pth',
    'models/efficientnet_full.pth'
]
DEFAULT_WEIGHTS = torch.tensor([0.1, 0.3, 0.6], dtype=torch.float32)
DEFAULT_TEMPERATURE = 1.0
CALIBRATED_T = DEFAULT_TEMPERATURE

def dyn_load(name: str, path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f'Missing required script: {path}')
    loader = importlib.machinery.SourceFileLoader(name, path)
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module

eff_mod = dyn_load('eff_mod_single', EFF_SCRIPT)
CBAMEfficientNetB0 = getattr(eff_mod, 'CBAMEfficientNetB0')

def load_model(path: str):
    m = CBAMEfficientNetB0(num_classes=4)
    if os.path.exists(path):
        state = torch.load(path, map_location=DEVICE)
        m.load_state_dict(state, strict=False)
    else:
        print(f'Warning: weight file missing: {path}')
    return m.to(DEVICE).eval()

_MODELS = [load_model(p) for p in WEIGHT_FILES]

TRANSFORM = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

@torch.no_grad()
def efficientnet_predict(image_path: str, snapshot_weights=None, temperature: float = None, full_only: bool = False, return_debug: bool=False):
    global CALIBRATED_T
    img = Image.open(image_path).convert('RGB')
    x = TRANSFORM(img).unsqueeze(0).to(DEVICE)
    models_sel = _MODELS[-1:] if full_only else _MODELS
    logits_list = [m(x) for m in models_sel]
    logits = torch.stack(logits_list, dim=0).squeeze(1)
    if snapshot_weights is None:
        if full_only:
            snapshot_weights = torch.tensor([1.0], dtype=torch.float32, device=DEVICE)
        else:
            snapshot_weights = DEFAULT_WEIGHTS[:len(logits_list)].to(DEVICE)
    else:
        snapshot_weights = snapshot_weights.to(DEVICE)
    snapshot_weights = snapshot_weights / snapshot_weights.sum()
    combined = (logits * snapshot_weights.view(-1,1)).sum(dim=0)
    T = CALIBRATED_T if temperature is None else max(1e-4, float(temperature))
    probs = torch.softmax(combined / T, dim=-1)
    pred_idx = int(probs.argmax().item())
    conf = float(probs[pred_idx].item())
    meta = {
        'weights': snapshot_weights.tolist(),
        'temperature': T,
        'full_only': full_only
    }
    if return_debug:
        meta['logits'] = logits.detach().cpu().tolist()
        meta['combined_logits'] = combined.detach().cpu().tolist()
    return CLASS_LABELS[pred_idx], conf, {c: float(probs[i].item()) for i,c in enumerate(CLASS_LABELS)}, meta

@torch.no_grad()
def calibrate_temperature(dataset_dir: str='archive/Testing', full_only: bool=False, t_min: float=0.3, t_max: float=1.5, t_step: float=0.05):
    global CALIBRATED_T
    images = []
    for cls_idx, cls in enumerate(CLASS_LABELS):
        cdir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(cdir):
            continue
        for name in os.listdir(cdir):
            if name.lower().endswith(('.png','.jpg','.jpeg')):
                images.append((os.path.join(cdir, name), cls_idx))
    if not images:
        raise RuntimeError('No images found for calibration.')
    models_sel = _MODELS[-1:] if full_only else _MODELS
    all_logits, all_labels = [], []
    for path, lbl in images:
        try:
            img = Image.open(path).convert('RGB')
        except Exception:
            continue
        x = TRANSFORM(img).unsqueeze(0).to(DEVICE)
        lstack = torch.stack([m(x) for m in models_sel], dim=0).squeeze(1)
        w = (torch.ones(len(models_sel), device=DEVICE) if full_only else DEFAULT_WEIGHTS[:len(models_sel)].to(DEVICE))
        w = w / w.sum()
        combined = (lstack * w.view(-1,1)).sum(dim=0)
        all_logits.append(combined.cpu())
        all_labels.append(lbl)
    all_logits = torch.stack(all_logits, dim=0)
    all_labels = torch.tensor(all_labels, dtype=torch.long)
    best_t, best_nll = None, float('inf')
    for T in torch.arange(t_min, t_max + 1e-9, t_step):
        logp = torch.log_softmax(all_logits / T.item(), dim=-1)
        nll = -logp[torch.arange(len(all_labels)), all_labels].mean().item()
        if nll < best_nll:
            best_nll = nll
            best_t = T.item()
    CALIBRATED_T = best_t if best_t is not None else DEFAULT_TEMPERATURE
    return {'best_temperature': CALIBRATED_T, 'nll': best_nll, 'samples': len(all_labels)}

@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        action = request.form.get('action','predict')
        if action == 'calibrate':
            full_only = request.form.get('full_only') == 'on'
            path = request.form.get('calib_path','archive/Testing')
            try:
                res = calibrate_temperature(path, full_only=full_only)
                return render_template('index.html', result=None, calib=res)
            except Exception as e:
                return render_template('index.html', result=None, calib_error=str(e))
        f = request.files.get('file')
        if f and f.filename:
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], f.filename)
            f.save(save_path)
            w_raw = request.form.get('eff_weights','')
            weights_tensor = None
            if w_raw:
                try:
                    vals = [float(x) for x in w_raw.replace(';',',').split(',') if x.strip()]
                    if vals:
                        weights_tensor = torch.tensor(vals, dtype=torch.float32)
                except Exception:
                    weights_tensor = None
            temp_field = request.form.get('temperature','')
            temp_value = None
            if temp_field:
                try: temp_value = float(temp_field)
                except: temp_value = None
            full_only = request.form.get('full_only') == 'on'
            debug_flag = request.form.get('debug') == 'on'
            label, conf, probs, meta = efficientnet_predict(save_path, snapshot_weights=weights_tensor, temperature=temp_value, full_only=full_only, return_debug=debug_flag)
            display = 'No Tumor' if label == 'notumor' else f'Tumor: {label}'
            return render_template('index.html', result=display, confidence=f'{conf*100:.2f}', file_path=f'/uploads/{f.filename}', probs=probs, meta=meta)
    return render_template('index.html', result=None)

@app.route('/uploads/<path:filename>')
def uploaded(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    print('EfficientNet app running at http://localhost:5000')
    print(f'Device: {DEVICE}')
    app.run(debug=True)
