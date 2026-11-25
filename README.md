# Parcel Triage – AI-Assisted Parcel Inspection

A proof of concept exploring how computer vision can support parcel inspection and quality control in logistics operations.

## Business Context

Manual inspection of parcels requires time and human attention. Computer vision can support this process by identifying potentially damaged packages and prioritizing those that require further inspection.

This project integrates a pre-trained YOLO model into a lightweight decision-support application, demonstrating how existing AI technologies can be adapted to operational business processes.

## Features

- Single and batch image processing
- Automated parcel damage detection
- Visual bounding boxes and confidence scores
- Configurable decision thresholds
- Rule-based inspection prioritization
- CSV and Excel export of results
- Local execution without external AI APIs

## Workflow

Parcel images → Computer vision model → Decision rules → Inspection priorities → Operational report

The application translates model predictions into three operational categories:

| Decision | Description |
|---|---|
| PASS | Eligible to proceed under the configured rules |
| REVIEW | Requires manual inspection |
| PRIORITY | Requires prioritized manual inspection |

Users can adjust confidence thresholds and observe how different inspection policies affect the number of parcels requiring human review.

### Decision rules

The first matching rule applies:

1. No parcel detected → **REVIEW**
2. Damage confidence ≥ PRIORITY threshold → **PRIORITY**
3. Damage confidence ≥ REVIEW threshold → **REVIEW**
4. "Normal" confidence ≥ PASS threshold → **PASS**
5. Otherwise → **REVIEW**

When a photo contains several detections, the highest damage confidence decides. Moving a threshold slider re-evaluates the results immediately, without running the model again.

## Technical Approach

The application uses an existing YOLO model for object detection. A lightweight Python decision layer translates model predictions into operational recommendations, while Streamlit provides an interactive interface for image processing, threshold adjustment and reporting.

No additional model training or external AI service is required.

**Technologies:** Python, Streamlit, YOLO, Ultralytics, Pandas.

## Getting Started

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The commands above are for Windows PowerShell. The model (about 5 MB) is automatically downloaded and its checksum verified on the first run. Subsequent image processing runs locally.

## Code Structure

The application is implemented in a single Python file, `app.py`, with five main functions:

| Function | Purpose |
|---|---|
| `download_model()` | Model download and verification |
| `load_model()` | Loads the model once and keeps it in memory |
| `detect()` | Image analysis and object detection |
| `decide()` | Rule-based operational decision-making |
| `draw_boxes()` | Visualization of model predictions |

The rest of the file is the Streamlit page: threshold sliders, image upload, results table and download buttons. The model location, minimum detection confidence and colours are set at the top of `app.py`, and the default thresholds in the sidebar section.

The implementation is intentionally lightweight, prioritizing readability, transparency and ease of adaptation.

## Limitations

This project is a proof of concept, not a production-ready inspection system.

The decision thresholds have not been empirically validated. Model predictions may be incorrect, particularly under challenging imaging conditions. A PASS recommendation does not guarantee the absence of damage.

The application demonstrates AI-assisted decision support rather than replacing human quality control. No claims are made regarding operational accuracy or cost savings.

## Model Credits and Licensing

This project was developed as a personal, non-commercial portfolio proof of concept.

The application uses the pre-trained [PackageDamage](https://huggingface.co/cvtechniques/PackageDamage) model and the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework. Credit belongs to their respective developers.

The application source code is released under the GNU AGPL-3.0 licence (see `LICENSE`). PackageDamage is labelled MIT on Hugging Face, although the applicable Ultralytics licensing terms should also be considered. The model card also lists two Roboflow datasets without stating their licences, and describes the model as intended for research and experimentation, to be used with human oversight.

Model weights and parcel photographs are not distributed with this repository.
