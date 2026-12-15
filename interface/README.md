# Interface: cervical cell screening (Gradio)

A simple web page on top of our trained models. Upload one Pap-smear cell image and it shows:

- **Decision:** Normal, or Abnormal (suspicious for cervical pre-cancer / cancer), with the ensemble confidence
- **U-Net mask:** cytoplasm (cyan) and nucleus (pink), with the nucleus-to-cytoplasm (N/C) ratio
- **Explainability:** ResNet-50 Grad-CAM and ViT-B/16 attention rollout

It uses exactly the same models and pre-processing as the notebook (Cell 30, FAST-RUN):
U-Net with a ResNet-34 encoder, ResNet-50 and ViT-B/16 (seed 42), test-time augmentation and soft voting.

## How to run it (Google Colab)

1. Open `code/AlOtaibi_Renad_CervicalCancer_Herlev_notebook.ipynb` in Colab and choose **Runtime › T4 GPU**.
2. Run **Cell 30 (FAST-RUN)** only. It mounts Google Drive and loads the trained weights from
   `MyDrive/Herlev_Project_v2_Clean/models/` (`unet_best.pt`, `resnet50_s42_best.pt`, `vit_b_16_s42_best.pt`).
   To skip its demo, set `DEMO_FROM_TEST = False` and `ASK_UPLOAD = False` first.
3. Add a new cell, paste the contents of `interface_cell.py` and run it.
4. Colab prints a public link (`https://….gradio.live`). Open it, upload a cell image and press **Analyse**.

Optional: create a `samples` folder in Colab and put the 5 demo images in it
(`sample_1 … sample_5` from the `interface/samples` folder); they show as clickable examples.

The model weights (about 5 GB) are not in the ZIP; they are kept on the team's Google Drive.

Academic prototype on the Herlev dataset, not a medical diagnosis.
