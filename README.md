# Foetal Ultrasound Analysis

Original HTML/CSS interface embedded as a local Streamlit custom component. No Flask server or Node build is needed.

## Deployment
Use Python 3.11. Copy the trained `.keras` files into `models/`, push this folder's contents to GitHub, then select `app.py` on Streamlit Community Cloud. For local use: `pip install -r requirements.txt` then `streamlit run app.py`.

Expected models: `effnetb0_lambda300_final.keras` and `hybrid_lambda300_lowlr_final.keras`. For the third model, add `cnn_final.keras` and uncomment the CNN line in `MODELS` in app.py. If weights exceed GitHub upload limits, arrange model hosting separately; models are not supplied. Match TensorFlow/Keras versions to training if necessary. Verify CLASS_NAMES, LANDMARK_NAMES and custom layer against training. Research prototype, not for clinical use.

Validation: Python and JavaScript syntax checks only; trained weights and live deployment not tested.
