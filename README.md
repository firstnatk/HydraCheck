# HydraCheck - Urine Hydration Tracker

EGBI 443 Image Processing in Medicine - final project.

Upload a photo of a urine sample cup (yellow lid). The app checks photo quality,
calibrates the color, finds the urine region, and classifies hydration with the
8-level Armstrong urine color chart. Saved samples are tracked through the day.

Run locally:

    pip install -r requirements.txt streamlit
    streamlit run urine_hydration.py

Screening tool only - not a medical diagnosis. Uploaded photos are deleted right
after analysis; only the result is stored.
