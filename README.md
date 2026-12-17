# Road Crack Detection

Road crack detection with a U-Net convolutional neural network (Keras / TensorFlow), including live inference from a camera.

Computer Vision course project, Central Asian University.

## Features

- U-Net based crack detection model (`models/road_crack_unet_model.keras`)
- Live detection from a camera feed (`src/live_crack_detection.py`, `src/live_crack_advanced.py`)
- Helper scripts to check the camera and the model (`src/test_camera.py`, `src/test_model.py`)
- Training and experiments notebook (`notebooks/finalproject.ipynb`)
- Project poster and research paper draft (`docs/`)

## Repository structure

    roadCrackDetection/
    |-- src/          detection and test scripts
    |-- models/       trained model
    |-- notebooks/    training and experiments
    |-- docs/         poster and research paper draft
    |-- scripts/      setup helper
    |-- requirements.txt
    `-- README.md

## Getting started

    git clone https://github.com/mooregamer12-hue/roadCrackDetection.git
    cd roadCrackDetection
    python -m venv venv
    venv\Scripts\activate          # Linux/macOS: source venv/bin/activate
    pip install -r requirements.txt

## Usage

Check that the camera works:

    python src/test_camera.py

Check that the model loads and runs:

    python src/test_model.py

Run live crack detection:

    python src/live_crack_detection.py
    python src/live_crack_advanced.py

## Documentation

- Research paper (draft): `docs/Research_Paper_230271_DRAFT.pdf`
- Poster: `docs/Poster_A1_230271.pdf`

## Author

Alisher Babadjanov, Computer Science, Central Asian University.

## License

Released under the MIT License. See `LICENSE`.