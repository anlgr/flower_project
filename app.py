import argparse
import base64
import io
import json
import os
import random
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

try:
    import torch
    from PIL import Image
    from torchvision import transforms
except ImportError:
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
    if os.path.exists(_venv_py) and os.path.normcase(sys.executable) != os.path.normcase(_venv_py):
        sys.exit(subprocess.call([_venv_py] + sys.argv))
    raise

from inference import _crop_rel, _resolve_file, load_model, open_image_any

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _pil_to_data_url(img, fmt="JPEG", quality=88):
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format=fmt, quality=quality)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else "image/png"
    return f"data:{mime};base64,{b64}"


def run_detailed_prediction(img, model, idx_to_class, cat_to_name, device="cpu", fast=False, topk=5):
    to_tensor = transforms.ToTensor()
    t0 = time.perf_counter()

    if fast:
        best_crop = transforms.CenterCrop(224)(transforms.Resize(256)(img))
        x = to_tensor(best_crop).unsqueeze(0).to(device)
        with torch.inference_mode():
            probs = model(x)[0]
            confs, pred_idxs = probs.topk(topk)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_region_label = "Merkez Kırpım (256 -> 224x224)"
    else:
        candidate_crops = []
        region_labels = []
        for sz in (256, 320, 384, 448, 512):
            candidate_crops.append(transforms.CenterCrop(224)(transforms.Resize(sz)(img)))
            region_labels.append(f"Merkez Ölçek {sz}px")

        pos_names = {
            (0.30, 0.42): "Sol Çiçek Kuşağı",
            (0.50, 0.40): "Üst-Merkez Odak",
            (0.70, 0.42): "Sağ Çiçek Kuşağı",
            (0.50, 0.52): "Alt-Merkez Odak",
        }
        for sz in (640, 800):
            resized = transforms.Resize(sz)(img)
            for cx, cy in ((0.30, 0.42), (0.50, 0.40), (0.70, 0.42), (0.50, 0.52)):
                candidate_crops.append(_crop_rel(resized, cx, cy, 224))
                region_labels.append(f"Buket Tarama {sz}px ({pos_names[(cx, cy)]})")

        views = []
        for c in candidate_crops:
            c_flip = c.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            views.append(to_tensor(c))
            views.append(to_tensor(c_flip))

        x = torch.stack(views).to(device)
        with torch.inference_mode():
            probs = model(x)
            region_probs = 0.5 * (probs[0::2] + probs[1::2])
            core_probs = region_probs[:5]
            best_region_idx = int(region_probs.max(dim=1).values.argmax().item())
            best_probs = 0.55 * region_probs[best_region_idx] + 0.45 * core_probs.mean(dim=0)
            confs, pred_idxs = best_probs.topk(topk)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        best_crop = candidate_crops[best_region_idx]
        best_region_label = region_labels[best_region_idx]

    predictions = []
    for rank, (conf, idx) in enumerate(zip(confs, pred_idxs), start=1):
        cid = idx_to_class[str(int(idx.item()))]
        cname = cat_to_name.get(cid, f"Class {cid}").title()
        predictions.append({
            "rank": rank,
            "class_id": int(cid),
            "class_name": cname,
            "confidence": round(float(conf.item()) * 100.0, 2),
        })

    best_conf = predictions[0]["confidence"]
    if best_conf >= 50.0:
        tier = "high"
        status_title = "Yüksek Güvenli Eşleşme"
        status_desc = "Model görseldeki çiçeği 102 sınıf içerisinden yüksek güvenle tanıdı."
    elif best_conf >= 25.0:
        tier = "medium"
        status_title = "Orta Düzey Güven (Zor Açı veya Benzer Tür)"
        status_desc = "Görsel uzak/zor bir açıdan çekilmiş olabilir veya 102 sınıf dışındaki benzer bir çiçek türüdür."
    else:
        tier = "low"
        status_title = "Düşük Güven Uyarısı"
        status_desc = "Görsel bir çiçek olmayabilir veya eğitimdeki 102 çiçek sınıfının dışındadır."

    return {
        "predictions": predictions,
        "elapsed_ms": round(elapsed_ms, 2),
        "mode": "fast" if fast else "tta",
        "region_label": best_region_label,
        "crop_preview": _pil_to_data_url(best_crop),
        "image_preview": _pil_to_data_url(img),
        "image_size": {"width": img.size[0], "height": img.size[1]},
        "tier": tier,
        "status_title": status_title,
        "status_desc": status_desc,
    }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>102 Sınıflı Çiçek Tanıma Sistemi — EfficientNetV2-B0</title>
  <style>
    :root {
      --bg: #0b1020;
      --card: #131b31;
      --card-2: #19233f;
      --border: #27355c;
      --text: #eef2ff;
      --muted: #9aa8c7;
      --accent: #10b981;
      --accent-2: #3b82f6;
      --warn: #f59e0b;
      --danger: #ef4444;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
      background: radial-gradient(circle at top right, #172554, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px 18px 48px;
    }
    .container { max-width: 1200px; margin: 0 auto; }
    header {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding-bottom: 20px; border-bottom: 1px solid var(--border); margin-bottom: 24px;
    }
    .brand h1 {
      font-size: 1.55rem; font-weight: 700;
      background: linear-gradient(90deg, #34d399, #60a5fa);
      -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .brand p { color: var(--muted); font-size: 0.92rem; margin-top: 4px; }
    .metrics-bar { display: flex; gap: 10px; flex-wrap: wrap; }
    .metric-pill {
      background: var(--card); border: 1px solid var(--border);
      padding: 8px 13px; border-radius: 10px; font-size: 0.82rem;
    }
    .metric-pill strong { color: #34d399; font-size: 0.95rem; display: block; }

    .grid {
      display: grid;
      grid-template-columns: 440px 1fr;
      gap: 22px;
    }
    @media (max-width: 940px) { .grid { grid-template-columns: 1fr; } }

    .card {
      background: rgba(19, 27, 49, 0.9);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 20px;
      box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
    }
    .card-title {
      font-size: 1.05rem; font-weight: 600; margin-bottom: 14px;
      display: flex; align-items: center; justify-content: space-between;
    }

    .dropzone {
      border: 2px dashed #3b4f84;
      border-radius: 14px;
      background: rgba(25, 35, 63, 0.55);
      padding: 26px 16px;
      text-align: center;
      cursor: pointer;
      transition: all 0.2s ease;
    }
    .dropzone:hover, .dropzone.dragover {
      border-color: #34d399;
      background: rgba(16, 185, 129, 0.08);
    }
    .dropzone-icon { font-size: 2.2rem; margin-bottom: 8px; }
    .dropzone h3 { font-size: 0.98rem; margin-bottom: 4px; }
    .dropzone p { font-size: 0.8rem; color: var(--muted); }

    .input-group { display: flex; gap: 8px; margin-top: 14px; }
    input[type="text"], input[type="search"] {
      flex: 1; background: var(--card-2); border: 1px solid var(--border);
      color: var(--text); padding: 10px 12px; border-radius: 10px; font-size: 0.88rem;
      outline: none;
    }
    input[type="text"]:focus, input[type="search"]:focus { border-color: var(--accent-2); }

    .btn {
      background: linear-gradient(135deg, #10b981, #059669);
      color: #fff; border: none; padding: 10px 15px; border-radius: 10px;
      font-weight: 600; font-size: 0.88rem; cursor: pointer; transition: opacity 0.15s;
      white-space: nowrap;
    }
    .btn:hover { opacity: 0.92; }
    .btn:disabled { opacity: 0.5; cursor: not-allowed; }
    .btn-secondary {
      background: var(--card-2); border: 1px solid var(--border); color: var(--text);
    }
    .btn-secondary:hover { border-color: #60a5fa; }

    .controls-row {
      display: flex; align-items: center; justify-content: space-between;
      gap: 10px; margin-top: 14px; padding-top: 14px; border-top: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .mode-switch {
      display: flex; background: var(--card-2); border-radius: 10px; padding: 3px;
      border: 1px solid var(--border);
    }
    .mode-btn {
      background: transparent; color: var(--muted); border: none;
      padding: 7px 11px; border-radius: 8px; font-size: 0.8rem; font-weight: 600; cursor: pointer;
    }
    .mode-btn.active {
      background: var(--accent-2); color: #fff;
    }

    .preview-box {
      margin-top: 16px;
      display: none;
      grid-template-columns: 1fr 125px;
      gap: 12px;
      align-items: start;
    }
    .preview-box.visible { display: grid; }
    .img-frame {
      background: #080c17; border: 1px solid var(--border); border-radius: 12px;
      overflow: hidden; text-align: center; position: relative;
    }
    .img-frame img {
      width: 100%; height: 220px; object-fit: contain; display: block;
    }
    .img-frame.crop img { height: 125px; object-fit: cover; }
    .img-caption {
      font-size: 0.73rem; color: var(--muted); padding: 6px 8px;
      background: rgba(19, 27, 49, 0.95); border-top: 1px solid var(--border);
    }

    .status-banner {
      padding: 14px 16px; border-radius: 12px; margin-bottom: 18px;
      border: 1px solid var(--border); background: var(--card-2);
      display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    .status-banner.high { border-color: rgba(16, 185, 129, 0.5); background: rgba(16, 185, 129, 0.1); }
    .status-banner.medium { border-color: rgba(245, 158, 11, 0.5); background: rgba(245, 158, 11, 0.1); }
    .status-banner.low { border-color: rgba(239, 68, 68, 0.5); background: rgba(239, 68, 68, 0.1); }
    .status-banner h4 { font-size: 0.95rem; margin-bottom: 3px; }
    .status-banner p { font-size: 0.82rem; color: var(--muted); }

    .hero-result {
      display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
      gap: 16px; padding: 18px; border-radius: 14px; background: var(--card-2);
      border: 1px solid var(--border); margin-bottom: 18px;
    }
    .hero-left .badge {
      display: inline-block; font-size: 0.75rem; font-weight: 700;
      padding: 4px 10px; border-radius: 999px; background: rgba(59, 130, 246, 0.2);
      color: #60a5fa; margin-bottom: 6px;
    }
    .hero-left h2 { font-size: 1.65rem; font-weight: 700; }
    .hero-left .sub { font-size: 0.83rem; color: var(--muted); margin-top: 4px; }
    .hero-conf { text-align: right; }
    .hero-conf .big-pct { font-size: 2rem; font-weight: 800; color: #34d399; }
    .hero-conf .time-tag { font-size: 0.8rem; color: var(--muted); }

    .gt-pill {
      display: none; margin-top: 8px; padding: 5px 10px; border-radius: 8px;
      font-size: 0.8rem; font-weight: 600;
    }
    .gt-pill.match { display: inline-block; background: rgba(16, 185, 129, 0.18); color: #34d399; }
    .gt-pill.mismatch { display: inline-block; background: rgba(239, 68, 68, 0.18); color: #f87171; }

    .bars-list { display: flex; flex-direction: column; gap: 11px; }
    .bar-item {
      background: var(--card-2); border: 1px solid var(--border);
      padding: 11px 14px; border-radius: 11px;
    }
    .bar-header {
      display: flex; justify-content: space-between; font-size: 0.88rem; margin-bottom: 6px;
    }
    .bar-track {
      height: 8px; background: #0d1326; border-radius: 999px; overflow: hidden;
    }
    .bar-fill {
      height: 100%; border-radius: 999px;
      background: linear-gradient(90deg, #3b82f6, #10b981);
      transition: width 0.35s ease;
    }

    .catalog-section { margin-top: 22px; }
    .catalog-grid {
      display: grid; grid-template-columns: repeat(auto-fill, minmax(175px, 1fr));
      gap: 9px; max-height: 280px; overflow-y: auto; margin-top: 12px; padding-right: 4px;
    }
    .cat-chip {
      background: var(--card-2); border: 1px solid var(--border);
      border-radius: 9px; padding: 8px 11px; font-size: 0.82rem;
      display: flex; align-items: center; justify-content: space-between;
      cursor: pointer; transition: border-color 0.15s, transform 0.1s;
    }
    .cat-chip:hover { border-color: #34d399; transform: translateY(-1px); }
    .cat-chip .cid {
      color: #60a5fa; font-weight: 700; font-size: 0.76rem;
      background: rgba(59, 130, 246, 0.14); padding: 2px 7px; border-radius: 6px;
    }
    .empty-state {
      text-align: center; padding: 55px 20px; color: var(--muted);
    }
    .empty-state .big { font-size: 2.6rem; margin-bottom: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <header>
      <div class="brand">
        <h1>102 Sınıflı Çiçek Tanıma Arayüzü</h1>
        <p>EfficientNetV2-B0 (TorchScript FP32) • Oxford 102 + Kaggle Hibrit Model Soup</p>
      </div>
      <div class="metrics-bar">
        <div class="metric-pill">Test Doğruluğu<strong>%99.63 (816/819)</strong></div>
        <div class="metric-pill">Tek Çekirdek CPU<strong>~31.5 ms (&le;50 ms)</strong></div>
        <div class="metric-pill">Model Boyutu<strong>22.79 MB (&le;35 MB)</strong></div>
        <div class="metric-pill">Yarışma Puanı<strong>99.78 / 100</strong></div>
      </div>
    </header>

    <div class="grid">
      <!-- Sol Panel: Görsel Yükleme & Kontroller -->
      <div class="card">
        <div class="card-title">
          <span>Görsel Girişi</span>
          <button class="btn btn-secondary" id="randomBtn" style="padding:6px 11px; font-size:0.78rem;">
            🎲 Rastgele Test Çiçeği Dene
          </button>
        </div>

        <input type="file" id="fileInput" accept="image/*" hidden />
        <div class="dropzone" id="dropzone">
          <div class="dropzone-icon">🌸</div>
          <h3>Görseli Sürükleyin veya Seçmek İçin Tıklayın</h3>
          <p>JPG, PNG, WEBP desteklenir • Panodan yapıştırmak için <strong>Ctrl + V</strong></p>
        </div>

        <div class="input-group">
          <input type="text" id="urlInput" placeholder="Görsel URL'si veya yerel dosya yolu yapıştırın..." />
          <button class="btn" id="urlBtn">Tahmin Et</button>
        </div>

        <div class="controls-row">
          <span style="font-size:0.83rem; color:var(--muted);">Çıkarım Modu:</span>
          <div class="mode-switch">
            <button class="mode-btn active" data-mode="tta" id="modeTta">Çoklu Ölçek TTA (Buket/Uzak)</button>
            <button class="mode-btn" data-mode="fast" id="modeFast">Hızlı Mod (&lt;35 ms)</button>
          </div>
        </div>

        <div class="preview-box" id="previewBox">
          <div class="img-frame">
            <img id="mainPreview" src="" alt="Yüklenen Görsel" />
            <div class="img-caption" id="imgMetaCaption">Orijinal Görsel</div>
          </div>
          <div class="img-frame crop">
            <img id="cropPreview" src="" alt="Model Kırpımı" />
            <div class="img-caption">224×224 Odak</div>
          </div>
        </div>
      </div>

      <!-- Sağ Panel: Tahmin Sonuçları -->
      <div class="card">
        <div class="card-title">
          <span>Model Tahmin Analizi</span>
          <span id="latencyBadge" style="font-size:0.8rem; color:var(--muted);">Hazır</span>
        </div>

        <div id="emptyState" class="empty-state">
          <div class="big">🔍</div>
          <h3>Henüz Bir Görsel Seçilmedi</h3>
          <p style="margin-top:6px; font-size:0.88rem;">
            Sol panelden bir çiçek fotoğrafı yükleyin, URL yapıştırın veya <strong>"Rastgele Test Çiçeği Dene"</strong> butonuna tıklayın.
          </p>
        </div>

        <div id="resultContent" style="display:none;">
          <div id="statusBanner" class="status-banner high">
            <div>
              <h4 id="statusTitle">Yüksek Güvenli Eşleşme</h4>
              <p id="statusDesc"></p>
            </div>
          </div>

          <div class="hero-result">
            <div class="hero-left">
              <span class="badge" id="topClassBadge">SINIF #1</span>
              <h2 id="topClassName">-</h2>
              <div class="sub" id="regionInfo">Odak Bölgesi: -</div>
              <div class="gt-pill" id="gtPill"></div>
            </div>
            <div class="hero-conf">
              <div class="big-pct" id="topConfPct">%0.00</div>
              <div class="time-tag" id="timeTag">0.0 ms</div>
            </div>
          </div>

          <h4 style="font-size:0.88rem; color:var(--muted); margin-bottom:10px;">En Yakın 5 Sınıf Olasılığı (Top-5)</h4>
          <div class="bars-list" id="barsList"></div>
        </div>
      </div>
    </div>

    <!-- Alt Panel: 102 Sınıf Kataloğu -->
    <div class="card catalog-section">
      <div class="card-title">
        <span>102 Çiçek Sınıfı Kataloğu (Test Etmek İçin Sınıfa Tıklayın)</span>
        <input type="search" id="catSearch" placeholder="Çiçek adı veya sınıf ID ara (örn: rose, lotus, 47)..." style="max-width:320px;" />
      </div>
      <div class="catalog-grid" id="catalogGrid"></div>
    </div>
  </div>

  <script>
    let currentMode = "tta";
    let catalogData = [];

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("fileInput");
    const urlInput = document.getElementById("urlInput");
    const urlBtn = document.getElementById("urlBtn");
    const randomBtn = document.getElementById("randomBtn");
    const modeTta = document.getElementById("modeTta");
    const modeFast = document.getElementById("modeFast");

    modeTta.addEventListener("click", () => {
      currentMode = "tta";
      modeTta.classList.add("active");
      modeFast.classList.remove("active");
    });
    modeFast.addEventListener("click", () => {
      currentMode = "fast";
      modeFast.classList.add("active");
      modeTta.classList.remove("active");
    });

    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("dragover"); });
    dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        handleFile(e.dataTransfer.files[0]);
      }
    });
    fileInput.addEventListener("change", () => {
      if (fileInput.files && fileInput.files[0]) handleFile(fileInput.files[0]);
    });

    window.addEventListener("paste", (e) => {
      const items = (e.clipboardData || {}).items || [];
      for (const item of items) {
        if (item.type && item.type.startsWith("image/")) {
          handleFile(item.getAsFile());
          break;
        }
      }
    });

    urlBtn.addEventListener("click", () => {
      const val = urlInput.value.trim();
      if (val) sendPredict({ source: val, fast: currentMode === "fast" });
    });
    urlInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter") urlBtn.click();
    });

    randomBtn.addEventListener("click", () => {
      sendPredict({ random_sample: true, fast: currentMode === "fast" });
    });

    function handleFile(file) {
      const reader = new FileReader();
      reader.onload = () => {
        sendPredict({ image_base64: reader.result, filename: file.name, fast: currentMode === "fast" });
      };
      reader.readAsDataURL(file);
    }

    async function sendPredict(payload) {
      const latencyBadge = document.getElementById("latencyBadge");
      latencyBadge.textContent = "Tahmin yapılıyor...";
      try {
        const res = await fetch("/api/predict", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const data = await res.json();
        if (!res.ok || data.error) {
          alert(data.error || "Tahmin sırasında hata oluştu.");
          latencyBadge.textContent = "Hata";
          return;
        }
        renderResult(data);
      } catch (err) {
        alert("Sunucu bağlantı hatası: " + err.message);
        latencyBadge.textContent = "Bağlantı Hatası";
      }
    }

    function renderResult(data) {
      document.getElementById("emptyState").style.display = "none";
      document.getElementById("resultContent").style.display = "block";

      const previewBox = document.getElementById("previewBox");
      previewBox.classList.add("visible");
      document.getElementById("mainPreview").src = data.image_preview;
      document.getElementById("cropPreview").src = data.crop_preview;
      document.getElementById("imgMetaCaption").textContent =
        `${data.image_size.width}×${data.image_size.height}px`;

      const top = data.predictions[0];
      document.getElementById("topClassBadge").textContent = `SINIF #${top.class_id}`;
      document.getElementById("topClassName").textContent = top.class_name;
      document.getElementById("topConfPct").textContent = `%${top.confidence.toFixed(2)}`;
      document.getElementById("regionInfo").textContent = `Odak Bölgesi: ${data.region_label}`;
      document.getElementById("timeTag").textContent =
        `${data.elapsed_ms.toFixed(1)} ms (${data.mode === "fast" ? "Hızlı Tek Geçiş" : "18x Çoklu Ölçek TTA"})`;
      document.getElementById("latencyBadge").textContent = `Çıkarım: ${data.elapsed_ms.toFixed(1)} ms`;

      const banner = document.getElementById("statusBanner");
      banner.className = `status-banner ${data.tier}`;
      document.getElementById("statusTitle").textContent = data.status_title;
      document.getElementById("statusDesc").textContent = data.status_desc;

      const gtPill = document.getElementById("gtPill");
      if (data.ground_truth) {
        const isMatch = data.ground_truth.class_id === top.class_id;
        gtPill.className = `gt-pill ${isMatch ? "match" : "mismatch"}`;
        gtPill.textContent = isMatch
          ? `✓ Gerçek Etiket: Sınıf #${data.ground_truth.class_id} (${data.ground_truth.class_name}) — Doğru Tahmin`
          : `✗ Gerçek Etiket: Sınıf #${data.ground_truth.class_id} (${data.ground_truth.class_name})`;
      } else {
        gtPill.className = "gt-pill";
      }

      const barsList = document.getElementById("barsList");
      barsList.innerHTML = "";
      for (const item of data.predictions) {
        const div = document.createElement("div");
        div.className = "bar-item";
        div.innerHTML = `
          <div class="bar-header">
            <span><strong>#${item.rank}</strong> ${item.class_name} <small style="color:var(--muted)">(Sınıf ${item.class_id})</small></span>
            <strong>%${item.confidence.toFixed(2)}</strong>
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width:${Math.max(1.5, item.confidence)}%"></div>
          </div>
        `;
        barsList.appendChild(div);
      }
    }

    async function loadCatalog() {
      const res = await fetch("/api/catalog");
      const data = await res.json();
      catalogData = data.classes || [];
      renderCatalog("");
    }

    function renderCatalog(filter) {
      const grid = document.getElementById("catalogGrid");
      grid.innerHTML = "";
      const q = filter.trim().toLowerCase();
      for (const c of catalogData) {
        if (q && !c.name.toLowerCase().includes(q) && String(c.id) !== q) continue;
        const chip = document.createElement("div");
        chip.className = "cat-chip";
        chip.title = "Bu sınıftan örnek bir test görseli dene";
        chip.innerHTML = `<span>${c.name}</span><span class="cid">#${c.id}</span>`;
        chip.addEventListener("click", () => {
          sendPredict({ sample_class_id: String(c.id), fast: currentMode === "fast" });
        });
        grid.appendChild(chip);
      }
    }

    document.getElementById("catSearch").addEventListener("input", (e) => {
      renderCatalog(e.target.value);
    });

    loadCatalog();
  </script>
</body>
</html>
"""


class FlowerUIHandler(BaseHTTPRequestHandler):
    model = None
    idx_to_class = None
    cat_to_name = {}
    test_dir = ""

    def log_message(self, fmt, *args):
        return

    def _send_json(self, payload, status=200):
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/catalog":
            classes = [
                {"id": cid, "name": self.cat_to_name.get(str(cid), f"Class {cid}").title()}
                for cid in range(1, 103)
            ]
            self._send_json({"classes": classes})
        else:
            self._send_json({"error": "Bulunamadı"}, status=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/api/predict":
            self._send_json({"error": "Bulunamadı"}, status=404)
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            fast = bool(body.get("fast", False))
            ground_truth = None

            if body.get("image_base64"):
                b64_data = body["image_base64"].split(",", 1)[-1]
                img = Image.open(io.BytesIO(base64.b64decode(b64_data))).convert("RGB")
            elif body.get("random_sample") or body.get("sample_class_id"):
                if not os.path.isdir(self.test_dir):
                    self._send_json(
                        {"error": "Örnek test klasörü (flower_data/test) bulunamadı. Lütfen kendi görselinizi yükleyin."},
                        status=400,
                    )
                    return
                req_cid = str(body.get("sample_class_id") or "")
                if req_cid and os.path.isdir(os.path.join(self.test_dir, req_cid)):
                    chosen_cid = req_cid
                else:
                    folders = [d for d in os.listdir(self.test_dir) if os.path.isdir(os.path.join(self.test_dir, d))]
                    chosen_cid = random.choice(folders)
                cdir = os.path.join(self.test_dir, chosen_cid)
                imgs = [os.path.join(cdir, f) for f in os.listdir(cdir) if os.path.isfile(os.path.join(cdir, f))]
                chosen_path = random.choice(imgs)
                img = Image.open(chosen_path).convert("RGB")
                ground_truth = {
                    "class_id": int(chosen_cid),
                    "class_name": self.cat_to_name.get(str(chosen_cid), f"Class {chosen_cid}").title(),
                    "path": os.path.relpath(chosen_path, _SCRIPT_DIR),
                }
            elif body.get("source"):
                img = open_image_any(body["source"])
            else:
                self._send_json({"error": "Görsel verisi gönderilmedi."}, status=400)
                return

            result = run_detailed_prediction(
                img, self.model, self.idx_to_class, self.cat_to_name, fast=fast, topk=5
            )
            if ground_truth:
                result["ground_truth"] = ground_truth
            self._send_json(result)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)


def _find_free_port(preferred=7860):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", preferred))
            return preferred
    except OSError:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description="102 Sınıflı Çiçek Tanıma Web Arayüzü")
    parser.add_argument("--model", type=str, default="model.pt", help="TorchScript model dosyası")
    parser.add_argument("--class-map", type=str, default="", help="Opsiyonel sınıf haritası")
    parser.add_argument("--cat-names", type=str, default="cat_to_name.json", help="Çiçek isimleri JSON")
    parser.add_argument("--test-dir", type=str, default="flower_data/test", help="Örnek test görselleri dizini")
    parser.add_argument("--port", type=int, default=7860, help="Web arayüzü portu")
    parser.add_argument("--no-browser", action="store_true", help="Tarayıcıyı otomatik açma")
    args = parser.parse_args()

    cat_path = _resolve_file(args.cat_names)
    cat_to_name = {}
    if os.path.isfile(cat_path):
        with open(cat_path, "r", encoding="utf-8") as f:
            cat_to_name = json.load(f)

    model, idx_to_class = load_model(args.model, args.class_map)

    FlowerUIHandler.model = model
    FlowerUIHandler.idx_to_class = idx_to_class
    FlowerUIHandler.cat_to_name = cat_to_name
    FlowerUIHandler.test_dir = os.path.join(_SCRIPT_DIR, args.test_dir)

    port = _find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), FlowerUIHandler)

    print(f"\n🌸 102 Sınıflı Çiçek Tanıma Arayüzü Çalışıyor: {url}")
    print("   Kapatmak için terminalde Ctrl+C tuşlarına basın.\n")

    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nArayüz kapatıldı.")
        server.server_close()


if __name__ == "__main__":
    main()
