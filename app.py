"""Minimal local demo (standard library server). Research only, not for diagnosis.

Usage: python app.py --checkpoint artifacts/checkpoints/original__camcnn__fold0.pt
"""

from __future__ import annotations

import argparse
import html
import io
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from alzheimers_camcnn.cli import camcnn_config  # noqa: E402
from alzheimers_camcnn.config import load_project  # noqa: E402
from alzheimers_camcnn.models import build_model  # noqa: E402
from alzheimers_camcnn.transforms import prepare  # noqa: E402

DISCLAIMER = ("Research code only. Not clinically validated. It cannot diagnose Alzheimer's "
              "disease or determine anyone's cognitive status.")
MAX_UPLOAD = 5 * 1024 * 1024
PAGE = """<!doctype html><meta charset="utf-8"><title>CAM-CNN research demo</title>
<body style="font-family:sans-serif;max-width:40rem;margin:2rem auto">
<h1>CAM-CNN research demo</h1><p><b>{disclaimer}</b></p>
<input type="file" id="f" accept="image/*"><pre id="out"></pre>
<script>
f.onchange = async () => {{
  const r = await fetch("/predict", {{method: "POST", body: f.files[0]}});
  out.textContent = await r.text();
}};
</script>"""


def classify(model, data: bytes, size: tuple[int, int], names: list[str]) -> str:
    with Image.open(io.BytesIO(data)) as image:
        array = np.array(image.convert("L").resize(size[::-1], Image.BILINEAR))
    with torch.no_grad():
        prob = torch.softmax(model(prepare(torch.from_numpy(array[None])))["logits"], 1)[0]
    lines = [f"{name:22s} {float(p):.3f}" for name, p in zip(names, prob)]
    return "\n".join(lines + ["", DISCLAIMER])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    project = load_project()
    model = build_model("camcnn", camcnn_config(), pretrained=False).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model.load_state_dict(state)
    size = tuple(project["dataset"]["image_size"])
    names = project["dataset"]["class_names"]

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code: int, body: str, kind: str = "text/plain") -> None:
            self.send_response(code)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.end_headers()
            self.wfile.write(body.encode("utf-8"))

        def do_GET(self) -> None:
            self.reply(200, PAGE.format(disclaimer=html.escape(DISCLAIMER)), "text/html")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", 0))
            if self.path != "/predict" or not 0 < length <= MAX_UPLOAD:
                self.reply(400, "send one image up to 5 MB to /predict")
                return
            try:
                self.reply(200, classify(model, self.rfile.read(length), size, names))
            except (OSError, ValueError):
                self.reply(400, "could not read that image")

    print(f"http://127.0.0.1:{args.port}  ({DISCLAIMER})")
    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
