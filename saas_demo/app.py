import io
import os
import sys
import time
from pathlib import Path

import numpy as np
import ruamel_yaml as yaml
import torch
from flask import Flask, jsonify, request
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizerFast

sys.path.append(str(Path(__file__).resolve().parents[1]))

from models.HAMMER import HAMMER


def text_input_adjust(text_input, fake_word_pos, device):
    input_ids_remove_sep = [x[:-1] for x in text_input.input_ids]
    max_len = max([len(x) for x in text_input.input_ids]) - 1
    input_ids_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in input_ids_remove_sep]
    text_input.input_ids = torch.LongTensor(input_ids_remove_sep_pad).to(device)

    attention_mask_remove_sep = [x[:-1] for x in text_input.attention_mask]
    attention_mask_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in attention_mask_remove_sep]
    text_input.attention_mask = torch.LongTensor(attention_mask_remove_sep_pad).to(device)

    fake_token_pos_batch = []
    for i in range(len(fake_word_pos)):
        fake_token_pos = []
        fake_word_pos_decimal = np.where(fake_word_pos[i].numpy() == 1)[0].tolist()
        subword_idx = text_input.word_ids(i)
        subword_idx_rm_cls_sep = subword_idx[1:-1]
        subword_idx_rm_cls_sep_array = np.array(subword_idx_rm_cls_sep)
        for token_idx in fake_word_pos_decimal:
            fake_token_pos.extend(np.where(subword_idx_rm_cls_sep_array == token_idx)[0].tolist())
        fake_token_pos_batch.append(fake_token_pos)

    return text_input, fake_token_pos_batch


class DemoPredictor:
    def __init__(self, config_path, checkpoint_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.config = yaml.load(open(config_path, "r"), Loader=yaml.Loader)
        self.tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
        self.transform = transforms.Compose(
            [
                transforms.Resize((self.config["image_res"], self.config["image_res"])),
                transforms.ToTensor(),
                transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ]
        )
        self.model = HAMMER(
            args=type("Args", (), {"token_momentum": False})(),
            config=self.config,
            text_encoder="bert-base-uncased",
            tokenizer=self.tokenizer,
            init_deit=False,
            use_text_pretrained=False,
        )
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
        self.model.load_state_dict(state_dict, strict=False)
        self.model = self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, image: Image.Image, text: str):
        image_tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        text_input = self.tokenizer(
            [text],
            max_length=128,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_token_type_ids=False,
        )
        fake_word_pos = torch.zeros((1, self.config["max_words"]))
        text_input, fake_token_pos = text_input_adjust(text_input, fake_word_pos, self.device)
        fake_image_box = torch.zeros((1, 4), dtype=torch.float32, device=self.device)
        label = ["orig"]

        start = time.perf_counter()
        logits_real_fake, logits_multicls, output_coord, _ = self.model(
            image_tensor,
            label,
            text_input,
            fake_image_box,
            fake_token_pos,
            alpha=0,
            is_train=False,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        prob = torch.softmax(logits_real_fake, dim=-1)[0]
        fake_prob = float(prob[1].item())
        real_prob = float(prob[0].item())
        multi_prob = torch.sigmoid(logits_multicls)[0].detach().cpu().numpy().tolist()
        bbox = output_coord[0].detach().cpu().numpy().tolist()

        risk = "高风险" if fake_prob >= 0.7 else "中风险" if fake_prob >= 0.4 else "低风险"
        return {
            "ai_fake_probability": round(fake_prob, 6),
            "human_real_probability": round(real_prob, 6),
            "risk_level": risk,
            "multiclass_scores": {
                "face_swap": round(float(multi_prob[0]), 6),
                "face_attribute": round(float(multi_prob[1]), 6),
                "text_swap": round(float(multi_prob[2]), 6),
                "text_attribute": round(float(multi_prob[3]), 6),
            },
            "suspicious_bbox_xywh_norm": [round(float(v), 6) for v in bbox],
            "latency_ms": round(elapsed_ms, 4),
        }


def create_app():
    root = Path(__file__).resolve().parents[1]
    config_path = root / "configs" / "train_lite_1000_200.yaml"
    checkpoint_path = root / "results_lite" / "logstage2_lite1000" / "checkpoint_best.pth"
    predictor = DemoPredictor(str(config_path), str(checkpoint_path))
    app = Flask(__name__)

    @app.get("/")
    def home():
        return """
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>DGM4 本地SaaS审核演示</title>
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <style>
    body { font-family: Arial, sans-serif; margin: 24px; max-width: 900px; }
    textarea { width: 100%; min-height: 120px; }
    .row { margin-bottom: 12px; }
    button { padding: 8px 14px; }
    pre { background: #f4f4f4; padding: 12px; overflow-x: auto; }
  </style>
</head>
<body>
  <h2>DGM4 轻量化多模态内容审核（本地）</h2>
  <div class="row">
    <input id="image" type="file" accept="image/*" />
  </div>
  <div class="row">
    <textarea id="text" placeholder="输入社交媒体文本内容"></textarea>
  </div>
  <div class="row">
    <button onclick="submitAudit()">开始审核</button>
  </div>
  <pre id="result">等待输入...</pre>
  <script>
    async function submitAudit() {
      const imageFile = document.getElementById('image').files[0];
      const text = document.getElementById('text').value;
      if (!imageFile || !text) {
        document.getElementById('result').textContent = '请上传图片并输入文本';
        return;
      }
      const form = new FormData();
      form.append('image', imageFile);
      form.append('text', text);
      const resp = await fetch('/api/audit', { method: 'POST', body: form });
      const data = await resp.json();
      document.getElementById('result').textContent = JSON.stringify(data, null, 2);
    }
  </script>
</body>
</html>
        """

    @app.post("/api/audit")
    def audit():
        if "image" not in request.files:
            return jsonify({"ok": False, "error": "缺少图片文件"}), 400
        text = request.form.get("text", "").strip()
        if not text:
            return jsonify({"ok": False, "error": "缺少文本内容"}), 400
        image_file = request.files["image"]
        image_bytes = image_file.read()
        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception:
            fallback = root / "figs" / "dataset.jpg"
            image = Image.open(fallback).convert("RGB")
        pred = predictor.predict(image, text)
        return jsonify({"ok": True, "result": pred})

    @app.get("/health")
    def health():
        return jsonify({"ok": True, "device": str(predictor.device)})

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="127.0.0.1", port=7860, debug=False)
