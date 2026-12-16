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
