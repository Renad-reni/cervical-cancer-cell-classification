# ===== Cell 31 — INTERFACE (Gradio): upload a cell image, get the diagnosis =====
# Run this cell right after Cell 30 (FAST-RUN). Cell 30 loads the trained U-Net, ResNet-50 and ViT-B/16
# from Google Drive; this cell only puts a simple web page on top of them.
# Tip: in Cell 30 set DEMO_FROM_TEST = False and ASK_UPLOAD = False to skip its demo and upload dialog.
#
# Upload one single-cell Pap-smear image and the page shows:
#   - the decision: Normal, or Abnormal (suspicious for cervical pre-cancer / cancer) with its confidence
#   - the U-Net mask (cyan = cytoplasm, pink = nucleus) and the N/C ratio
#   - the ResNet-50 Grad-CAM and the ViT attention rollout (where each model looked)
# Academic prototype on the Herlev dataset, not a medical diagnosis.

import subprocess, sys
try:
    import gradio as gr
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gradio"], check=True)
    import gradio as gr

import os, glob, tempfile
import numpy as np, torch
from PIL import Image

for _name in ["unet", "rn", "vt", "letterbox", "to_tensor", "prep_cls", "gradcam_resnet", "vit_attention",
              "tta_prob", "make_overlay", "heat_overlay"]:
    assert _name in globals(), f"'{_name}' is missing: run Cell 30 (FAST-RUN) first"


def analyse_cell(img):
    """Same pipeline as fast_infer() in Cell 30, returned as text + three pictures."""
    if img is None:
        return "Please upload a cell image.", None, None, None
    raw = np.array(img.convert("RGB"))
    im, valid = letterbox(raw)
    with torch.no_grad():
        pm = unet(to_tensor(im)[None].to(DEVICE)).argmax(1)[0].cpu().numpy().astype(np.uint8)
    pm[~valid] = 0
    x = prep_cls(im)[None].to(DEVICE)
    cam, att = gradcam_resnet(rn, x), vit_attention(vt, x)
    pr, pv = tta_prob(rn, im), tta_prob(vt, im)
    pe = (pr + pv) / 2
    cyt, nuc = int((pm == 1).sum()), int((pm == 2).sum())
    nc = nuc / max(cyt, 1)

    abnormal = pe >= 0.5
    conf = 100 * max(pe, 1 - pe)
    fmt = lambda p: f"{'Abnormal' if p >= .5 else 'Normal'} ({100 * max(p, 1 - p):.1f}%)"
    lines = [
        f"## {'🔴 Abnormal: suspicious for cervical pre-cancer / cancer' if abnormal else '🟢 Normal cell'}",
        f"**Ensemble confidence: {conf:.1f}%**  (probability of Abnormal = {pe:.3f})",
        "",
        "| Model (TTA) | Decision |",
        "|---|---|",
        f"| ResNet-50 | {fmt(pr)} |",
        f"| ViT-B/16 | {fmt(pv)} |",
        f"| **Ensemble** | **{fmt(pe)}** |",
        "",
        f"**Morphometry (U-Net):** nucleus {nuc} px · cytoplasm {cyt} px · **N/C ratio {nc:.3f}**",
    ]
    if "source_of" in globals() and getattr(img, "filename", None):
        lines.append(f"\nSource: {source_of(img.filename)}")
    if nuc == 0:
        lines.append("\n⚠️ No nucleus detected: the image may not be a single-cell Pap-smear crop.")
    lines.append("\n_Academic prototype on the Herlev dataset, not a medical diagnosis._")
    return "\n".join(lines), make_overlay(im, pm), heat_overlay(im, cam), heat_overlay(im, att)


with gr.Blocks(title="Cervical cell screening") as demo:
    gr.Markdown(
        "# 🔬 Cervical cancer cell screening from Pap-smear images\n"
        "Upload **one single-cell** Pap-smear image and press **Analyse**. "
        "The U-Net finds the nucleus and cytoplasm, and the ResNet-50 + ViT-B/16 ensemble decides "
        "**Normal** or **Abnormal**.\n\n"
        "*DIP project, Section 3060, Taif University · Supervisor: Dr. Schahrazad Soltane*"
    )
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="pil", label="Cell image", height=320)
            btn = gr.Button("Analyse", variant="primary")
        with gr.Column(scale=1):
            out_txt = gr.Markdown()
    with gr.Row():
        out_seg = gr.Image(label="U-Net mask (cyan = cytoplasm, pink = nucleus)")
        out_cam = gr.Image(label="ResNet-50 Grad-CAM (red = where it looked)")
        out_att = gr.Image(label="ViT-B/16 attention rollout")
    btn.click(analyse_cell, inp, [out_txt, out_seg, out_cam, out_att])
    inp.upload(analyse_cell, inp, [out_txt, out_seg, out_cam, out_att])

    # put the 5 demo images (sample_1 ... sample_5) in a "samples" folder next to the notebook
    examples = sorted(glob.glob("samples/*.png") + glob.glob("samples/*.jpg") + glob.glob("samples/*.bmp"))
    if examples:
        gr.Examples(examples, inp, label="Demo images (click one, then Analyse)")

demo.launch(share=True, debug=False)   # Colab prints a public link: open it in a new tab
