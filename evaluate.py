import argparse
import json
import os
import subprocess
import sys
import time
import warnings

try:
    import timm
    import torch
    import torch.nn as nn
    from PIL import Image
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms
except ImportError:
    _venv_py = os.path.join(os.path.dirname(os.path.abspath(__file__)), "venv", "Scripts", "python.exe")
    if os.path.exists(_venv_py) and os.path.normcase(sys.executable) != os.path.normcase(_venv_py):
        sys.exit(subprocess.call([_venv_py] + sys.argv))
    raise

warnings.filterwarnings("ignore", category=FutureWarning)


class WithNormAndSoftmax(nn.Module):
    """Hocanın yönergesine uygun: [0, 1] aralığında giriş alır, içeride normalize eder ve [B, 102] Softmax olasılığı döndürür."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        mean = torch.tensor([0.485, 0.456, 0.406])
        std = torch.tensor([0.229, 0.224, 0.225])
        self.register_buffer("m", mean.view(1, 3, 1, 1))
        self.register_buffer("s", std.view(1, 3, 1, 1))
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        logits = self.net((x - self.m) / self.s)
        return self.softmax(logits)


class NumericOrderTestDataset(Dataset):
    """Klasör adlarını ('1'..'102') doğrudan sayısal sıraya (pozisyon i -> sınıf i+1) göre etiketleyen test veri seti."""

    def __init__(self, root_dir, transform):
        self.samples = []
        self.transform = transform
        for folder_name in sorted(os.listdir(root_dir), key=lambda x: int(x)):
            folder_path = os.path.join(root_dir, folder_name)
            if not os.path.isdir(folder_path):
                continue
            label_idx = int(folder_name) - 1  # Pozisyon 0 = Sınıf 1, ..., Pozisyon 101 = Sınıf 102
            for fn in sorted(os.listdir(folder_path)):
                fpath = os.path.join(folder_path, fn)
                if os.path.isfile(fpath):
                    self.samples.append((fpath, label_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="tf_efficientnetv2_b0.in1k")
    parser.add_argument("--weights", type=str, default="runs/effv2b0/best_weights.pth")
    parser.add_argument("--class-map", type=str, default="runs/effv2b0/class_map.json")
    parser.add_argument("--data-dir", type=str, default="flower_data/test")
    parser.add_argument("--export-path", type=str, default="model.pt")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    base_model = timm.create_model(args.arch, pretrained=False, num_classes=102)
    base_model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    base_model.eval()

    # ImageFolder alfabetik sırasını ('1', '10', '100'...) sayısal sıraya (pozisyon 0 -> sınıf 1, ..., pozisyon 101 -> sınıf 102) dönüştür
    with open(args.class_map, "r", encoding="utf-8") as f:
        idx_to_class = json.load(f)
    class_to_old_idx = {int(cls_name): int(old_idx) for old_idx, cls_name in idx_to_class.items()}
    perm = torch.tensor([class_to_old_idx[i + 1] for i in range(102)], dtype=torch.long)

    with torch.no_grad():
        base_model.classifier.weight.copy_(base_model.classifier.weight[perm])
        base_model.classifier.bias.copy_(base_model.classifier.bias[perm])

    wrapped_model = WithNormAndSoftmax(base_model).eval().cpu()

    dummy = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        traced = torch.jit.freeze(torch.jit.trace(wrapped_model, dummy))
        traced.save(args.export_path)

    size_mb = os.path.getsize(args.export_path) / (1024 * 1024)
    size_score = min(100.0, (35.0 / size_mb) * 100.0)

    # Hocanın kontrol adımı (Step 3)
    ts_model = torch.jit.load(args.export_path, map_location="cpu")
    ts_model.eval()
    with torch.inference_mode():
        check_out = ts_model(torch.rand(1, 3, 224, 224))
        print(f"[Step 3 Kontrol] Çıkış Boyutu: {check_out.shape} | Olasılık Toplamı: {check_out.sum().item():.6f} | Min: {check_out.min().item():.6f} | Max: {check_out.max().item():.6f}")

    ts_opt = torch.jit.optimize_for_inference(ts_model)
    with torch.inference_mode():
        for _ in range(20):
            _ = ts_opt(dummy)
        times = []
        for _ in range(200):
            t0 = time.perf_counter()
            _ = ts_opt(dummy)
            times.append((time.perf_counter() - t0) * 1000.0)
    avg_ms = sum(times) / len(times)
    speed_score = min(100.0, (50.0 / avg_ms) * 100.0)

    # Hocanın değerlendiricisi gibi SADECE Resize(256) + CenterCrop(224) + ToTensor() [0, 1] aralığı (Normalize YOK)
    eval_tf = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ])
    loader = DataLoader(NumericOrderTestDataset(args.data_dir, transform=eval_tf), batch_size=32)
    correct, total = 0, 0
    with torch.inference_mode():
        for x, y in loader:
            probs = ts_model(x)
            correct += (probs.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    acc = (correct / total) * 100.0
    final = (0.60 * acc) + (0.25 * speed_score) + (0.15 * size_score)
    print(f"Acc: {acc:.2f}% ({correct}/{total}) | Hız: {avg_ms:.2f} ms ({speed_score:.1f}p) | Boyut: {size_mb:.2f} MB ({size_score:.1f}p) | FİNAL: {final:.2f}")


if __name__ == "__main__":
    main()

