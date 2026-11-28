# Deep Learning-Based Vehicle Damage Detection for Automated Insurance Claim Assessment

A three-stage deep learning pipeline that takes a vehicle photo and returns whether the vehicle is damaged, the type of damage, and its severity, with a Grad-CAM heatmap for every prediction. It is served through a Streamlit web app.

**Author:** YOUR NAME
**Course / Institution:** YOUR COURSE, YOUR INSTITUTION

## How it works

```
Uploaded photo
      |
Stage 0: damaged or whole?
      |-- whole   -> cross-check with Model 1, then report
      |-- damaged -> Model 1 (damage type) + Model 2 (severity)
                          |
              Grad-CAM overlays + auto-generated summary line
```

| Stage | Task | Classes | Backbone | Validation accuracy |
|---|---|---|---|---|
| Stage 0 | Damaged vs. whole | 2 | EfficientNetB0 | 93.7% |
| Model 1 | Damage type | 6 (crack, dent, glass shatter, lamp broken, scratch, tire flat) | EfficientNetB0 (fine-tuned) | 83.2% |
| Model 2 | Severity | 3 (minor, moderate, severe) | EfficientNetB3 (frozen, label smoothing) | 68.2% |

## Run the app

The project was built and tested on **Python 3.10**. TensorFlow 2.13 does not support Python 3.12.

```bash
git clone YOUR_REPO_URL
cd YOUR_REPO_NAME
pip install -r requirements.txt
streamlit run car_damage.py
```

Run the command from the repository root so the relative paths to `final_models/` resolve.

## Repository contents

| Path | Description |
|---|---|
| `car_damage.py` | Streamlit app |
| `damage_detection.ipynb` | Training and evaluation record for all three models |
| `final_models/` | The three trained models: `stage0_damaged_vs_whole.h5`, `model1_damage_type.h5`, `model2_severity.h5` |
| `requirements.txt` | Python dependencies |
| `screenshots/` | Example app outputs |

The notebook is a record of the experiments and results. To keep the file small, the saved images were removed from every cell except the Grad-CAM cells. Some cells modify data on disk (folder rebuilds, image removal), so it is not meant to be re-run from top to bottom.

## Datasets

The datasets are not stored in this repository because of their size. Download them here: **DRIVE LINK**

| Dataset | Used for | Source |
|---|---|---|
| Car Damage Detection (damaged / whole) | Stage 0 | Kaggle: anujms/car-damage-detection |
| CarDD-derived multiclass export | Model 1 | Roboflow (single-label images only) |
| Car Damage Severity Assessment | Model 2 | Roboflow: CSP650 |
| Additional moderate-class images | Model 2 | Roboflow: beena-txfr0/car-damage-severity-nynst |

Model 1 data was filtered to single-label images and converted to class folders. For Model 2, the severe class was re-split to give a reliable test set, and the moderate class was cleaned after manual review found mislabeled images.

## Known limitations

- Severity classification (68.2%) is less reliable than damage detection or damage type. Minor, moderate and severe form a continuous scale, and the moderate class overlaps both neighbors.
- Crack (Model 1) and moderate (Model 2) are the weakest classes.
- Stage 0 can misjudge a damaged vehicle photographed in a clean, full-frame composition (shortcut learning). The app mitigates this by cross-checking with Model 1 and flagging conflicts. This reduces the risk but does not remove it.
- Low-confidence results are flagged in the app for manual review. Treat the output as first-level triage, not a final claim decision.

## Tech stack

Python 3.10, TensorFlow/Keras 2.13, EfficientNet transfer learning, Grad-CAM, Streamlit, OpenCV.
