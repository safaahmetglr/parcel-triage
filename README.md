# Parcel Triage – AI-Assisted Parcel Inspection

An Applied AI proof of concept that shows how computer vision can help logistics teams decide which parcels need a closer look. Parcel Triage is an independently developed, personal and non-commercial portfolio project. It uses an existing pre-trained model, [PackageDamage](https://huggingface.co/cvtechniques/PackageDamage) by Evan Ancheta, which was not trained or modified in this project.

![Parcel Triage demo: upload photos, see detections, change thresholds, download the report](docs/demo.gif)

## Business Problem

In logistics operations, damaged parcels that go undetected can lead to customer complaints, returns, compensation claims, additional handling costs and delivery delays.

However, manually inspecting every parcel can be time-consuming, particularly in high-volume logistics environments. Inspection decisions may also vary between employees.

This raises a practical question:

**Can computer vision help logistics teams identify potentially damaged parcels, prioritize manual inspections and standardize quality-control decisions?**

Parcel Triage explores this question by integrating a pre-trained object detection model into an AI-assisted inspection workflow.

## Proposed Solution

A pre-trained model looks at each parcel photo and reports whether it sees a damaged or a normal parcel, with a confidence score. Configurable rules turn those scores into one of three inspection decisions, and people keep the final say on everything that is not a clear PASS.

```mermaid
flowchart LR
    subgraph MANUAL["Manual workflow"]
        direction LR
        A1["Parcel arrives"] --> A2["Staff inspect every parcel"]
        A2 --> A3["Decisions may vary between people"]
        A3 --> A4["Findings documented by hand"]
    end
    subgraph AI["AI-assisted workflow"]
        direction LR
        B1["Parcel photo"] --> B2["Model detects damaged / normal parcels"]
        B2 --> B3{"Decision rules<br/>and thresholds"}
        B3 -->|PASS| B4["Proceeds under the configured rules"]
        B3 -->|REVIEW| B5["Manual inspection"]
        B3 -->|PRIORITY| B6["Prioritized manual inspection"]
        B4 --> B7["Structured report<br/>CSV / Excel"]
        B5 --> B7
        B6 --> B7
    end
```

## Potential Business Value

- **Quality control:** Identify potentially damaged parcels before further handling or delivery.
- **Operational efficiency:** Prioritize parcels that require human attention.
- **Process standardization:** Apply consistent and configurable inspection rules.
- **Reporting automation:** Reduce manual documentation through structured inspection reports.
- **Decision support:** Assist employees rather than replace human judgment.

These benefits represent potential applications of the technology, rather than empirically validated outcomes of this proof of concept.

## How It Works

Upload one photo or many, adjust the thresholds in the sidebar, and read the decisions in the results table. Boxes and confidence scores are drawn on every photo, and the table downloads as CSV or Excel.

![Parcel Triage interface](docs/screenshot.png)

The application translates model predictions into three operational categories:

| Decision | Description |
|---|---|
| PASS | Eligible to proceed under the configured rules |
| REVIEW | Requires manual inspection |
| PRIORITY | Requires prioritized manual inspection |

Users can adjust confidence thresholds and observe how different inspection policies affect the number of parcels requiring human review. In the demo above, raising the PRIORITY threshold from 0.60 to 0.90 moves the 0.88 doorstep parcel from PRIORITY to REVIEW without running the model again.

### Example decisions

Real application output on three photos, using the default thresholds:

![PASS, REVIEW and PRIORITY examples](docs/examples.png)

| Decision | What the model saw | Why |
|---|---|---|
| PASS | Normal parcel, confidence 0.82 | No damage found and the model is confident the parcel is normal |
| REVIEW | Damage, confidence 0.41 | Possible damage, but below the PRIORITY threshold |
| PRIORITY | Damage, confidence 0.88 | High-confidence damage |

### Decision rules

The first matching rule applies:

1. No parcel detected → **REVIEW**
2. Damage confidence ≥ PRIORITY threshold → **PRIORITY**
3. Damage confidence ≥ REVIEW threshold → **REVIEW**
4. "Normal" confidence ≥ PASS threshold → **PASS**
5. Otherwise → **REVIEW**

When a photo contains several detections, the highest damage confidence decides. Moving a threshold slider re-evaluates the results immediately.

## Technical Approach

The application uses an existing YOLO model for object detection. A lightweight Python decision layer translates model predictions into operational recommendations, while Streamlit provides an interactive interface for image processing, threshold adjustment and reporting.

No additional model training or external AI service is required, and photos are processed locally.

**Technologies:** Python, Streamlit, YOLO, Ultralytics, Pandas.

## The Model

Parcel Triage does not include a model of its own. It uses an existing, publicly available model and runs it unchanged.

| | |
|---|---|
| **Model** | [PackageDamage](https://huggingface.co/cvtechniques/PackageDamage) on Hugging Face |
| **Author** | Evan Ancheta (`cvtechniques`), as named on the model card |
| **Architecture** | YOLO11n object detection ([Ultralytics](https://github.com/ultralytics/ultralytics)), fine-tuned by its author from COCO weights |
| **Detects** | Two classes: `damaged` and `normal` parcels |
| **Training data** | Two Roboflow Universe package-detection datasets, as listed on the model card |
| **Used here** | Downloaded from Hugging Face at a pinned revision (`fd5c469`) and checked against a SHA-256 checksum. Not retrained, fine-tuned or otherwise modified |

What this project adds is everything around the model: the decision rules, adjustable thresholds, interface and reporting. The model card reports the author's own evaluation results. They were not reproduced here and do not describe how the model performs on other photos.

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

**Known false positive.** The model only knows two classes, damaged and normal. On a desk photo with no parcel in it, it still labelled a phone, a notebook and a keyboard as "normal", so the rules returned PASS. Only photos where nothing is detected at all go to REVIEW.

![Desk photo without a parcel that receives PASS](docs/false_positive.png)

This version also has no photo-quality check, so blurry or dark photos are processed like any other.

## Model Credits and Licensing

This project was developed as a personal, non-commercial portfolio proof of concept.

The application uses the pre-trained [PackageDamage](https://huggingface.co/cvtechniques/PackageDamage) model by Evan Ancheta and the [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) framework. Credit for the model and the framework belongs to their respective developers; neither was developed in this project.

The application source code is released under the GNU AGPL-3.0 licence (see `LICENSE`). PackageDamage is labelled MIT on Hugging Face, although the applicable Ultralytics licensing terms should also be considered. The model card also lists two Roboflow datasets without stating their licences, and describes the model as intended for research and experimentation, to be used with human oversight.

Model weights are not distributed with this repository.

### Image credits

The photographs shown in the screenshots, GIF and examples are from Wikimedia Commons. They are resized and overlaid with the application's detection boxes. The original photo files are not part of this repository.

| Photo | Author | Licence |
|---|---|---|
| [Damaged fragile parcel delivered to doorstep](https://commons.wikimedia.org/wiki/File:Damaged_fragile_parcel_delivered_to_doorstep.jpg) | Meanwell Packaging | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| [Damaged Cardboard Box Labelled Fragile](https://commons.wikimedia.org/wiki/File:Damaged_Cardboard_Box_Labelled_Fragile.jpg) | Meanwell Packaging | [CC BY 2.0](https://creativecommons.org/licenses/by/2.0) |
| [Amazon Box](https://commons.wikimedia.org/wiki/File:Amazon_Box.JPG) | David | Public domain |
| [Top Workspace Office](https://commons.wikimedia.org/wiki/File:Top_Workspace_Office.jpg) | Kristin Hardwick | [CC0](https://creativecommons.org/publicdomain/zero/1.0/) |
