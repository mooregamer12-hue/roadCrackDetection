# Fine Road Crack Detection
Babadjanov Alisher (230271), Central Asian University.

## Reproduce historical notebook results
Open `finalproject.ipynb` in Google Colab, select a GPU runtime, run cells in order. Dataset: https://github.com/cuilimeng/CrackForest-dataset (check reuse terms). The notebook uses 118 images, 80/20 split, seed 42, Adam, binary cross-entropy, batch 8, 20+30 epochs. Validation is reused for evaluation; results are not independent test scores. Export the trained model with `unet_model.save('road_crack_unet_model.keras')`.

## Live deployment (existing Windows/WSL2 setup)
Copy your actual `live_crack_advanced.py`, `road_crack_unet_model.keras`, `roadcrack_setup.sh`, `test_model.py`, `test_camera.py` and `requirements.txt` into the repository before publishing. These local files are not included in this package. Do not commit credentials or private stream addresses. Check model/data redistribution terms; if necessary provide a permitted model download link or training instructions.

In Ubuntu WSL2, use Python 3.12 and install `tensorflow[and-cuda]==2.21.0`, `opencv-python`, `numpy`, `matplotlib` in a virtual environment. NVIDIA WSL driver and GUI dependencies are required. On the already configured laptop:

```bash
source ~/roadcrack_setup.sh
cd '/mnt/e/uni project alisher1'
python live_crack_advanced.py
```
Start OctoStream on the iPhone first and set URL in the script to the current RTSP address. Use the same Wi-Fi network. Press 1 for whole-frame, 2 for tiled, +/- to adjust threshold, q to exit. Input 256x256 RGB, normalized /255; stride 192, nominal overlap 25%, initial threshold 0.30.

## Evidence and limitations
Notebook mean IoU: Canny 0.0245, U-Net 0.5047 (24 reused validation images). Synthetic single-input GPU benchmark: 43.53 ms. Live tiled accuracy comparison is pending; poster images are AI-generated illustrations. AI assistance was used for implementation guidance and documentation. See paper for limitations.

## Установка

    python -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
