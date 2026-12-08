# Handwritten Digit Recognition

This Streamlit app classifies an uploaded handwritten digit image (0–9) using
the included `model.keras` MNIST model.

## Run locally

From this directory, install the dependencies and start the app:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Render

Create a **Web Service** connected to this repository and configure:

- **Root Directory:** `projects/Digit_Classification`
- **Runtime:** Python 3.12
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.address 0.0.0.0 --server.port $PORT`

Keep `model.keras` in this directory and commit it with the app; the model is
loaded from the app's location at startup.