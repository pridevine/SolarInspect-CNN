<<<<<<< HEAD
# SolarInspect AI

Streamlit inference application for the trained CSIR 20221008 solar-cell microcrack U-Net.

## 1. Add the two exported files

Copy these files from Google Drive into `models/`:

- `solar_microcrack_unet.pth`
- `model_config.json`

The final folder should look like:

```text
SolarInspect-AI/
├── app.py
├── model.py
├── inference.py
├── requirements.txt
└── models/
    ├── solar_microcrack_unet.pth
    └── model_config.json
```

The checkpoint is intentionally not bundled in this source ZIP. It must be copied from your own Google Drive export.

## 2. Install dependencies

Open a terminal in this folder:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install:

```bash
pip install -r requirements.txt
```

## 3. Run the application

```bash
streamlit run app.py
```

## Notes

- The app does not train or fine-tune the network.
- It reconstructs the U-Net architecture shown in the supplied Colab screenshots.
- It loads the checkpoint strictly; a mismatch will be reported rather than silently ignored.
- The default threshold comes from `model_config.json` (0.70 in the supplied configuration).
- The model accepts grayscale images resized to 512 × 512 and scales pixel values to [0, 1].
- Probability maps are resized back to the uploaded image dimensions for display.
- The application reports predicted pixel coverage. It does not treat this as a calibrated whole-panel defect probability.

If the checkpoint load reports missing or unexpected keys, verify that the exported `.pth` file is the checkpoint from this exact U-Net run.
=======
# SolarInspect AI – Solar Cell Microcrack Detection

SolarInspect AI is a deep learning-based application designed to detect and segment microcracks in solar cells using electroluminescence (EL) images. It uses a **U-Net architecture implemented in PyTorch** to perform pixel-level binary segmentation, identifying potential crack regions and generating visual outputs to assist solar panel inspection.

The project uses the **CSIR 20221008 dataset** and applies image preprocessing techniques such as grayscale conversion, resizing, and normalization before model inference. The trained model generates crack probability maps, binary segmentation masks, and highlighted overlays to make detected regions easier to interpret.

A **Streamlit-based web interface** provides an accessible platform to upload EL images, run inspections, and view prediction results alongside useful inspection statistics.

### Key Features
- AI-based microcrack detection in solar cell EL images.
- Pixel-level segmentation using a PyTorch U-Net model.
- Image preprocessing and normalization pipeline.
- Crack probability heatmap and binary mask generation.
- Red overlay visualization of predicted crack regions.
- Crack coverage percentage calculation.
- Interactive Streamlit dashboard for image inspection.

### Tech Stack
- Python
- PyTorch
- U-Net
- OpenCV
- NumPy
- Matplotlib
- Streamlit

**Objective:** To explore how deep learning and image segmentation can support automated solar cell defect inspection and help identify potential microcrack regions in electroluminescence images.
>>>>>>> ea1a4bd5b5320d499ad2a6d1640bb1e5ca925fe2
