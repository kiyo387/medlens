# Medicine Strip Simplifier for Elderly Patients

Simple, single-page assistive healthcare app built from `presentations/02_Prescription_Medicine_Strip_Simplifier.pptx` — supports both **printed prescriptions** and **real Indian medicine blister strips**.

> **Assistive formatting only:** Never prescribes, alters dosages, or replaces a doctor or pharmacist.

---

## Quick Start

```powershell
cd "mini project"
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Real Medicine Strip Detection (Dataset + Trained Model)

- **Dataset (`dataset/build_strip_dataset.py`):**
  - Source: Hugging Face `dmedhi/indian-medicines` (`data/indian_medicines_catalog.csv`: **7,891** real Indian tablet/capsule entries with `uses` and `side_effects`).
  - Downloaded **813 unique real strip photos** across **100 brand families** (`600` train / `213` unseen val, **0** hash overlap, **0** download failures).
- **Trained Vision Model (`models/train_strip_classifier.py`):**
  - Architecture: **EfficientNet-B0** (ImageNet pretrained + RAM-cached fine-tuning on **NVIDIA GeForce RTX 4050 Laptop GPU**, 18 epochs, `528.4s`).
  - Phone-camera augmentations: rotation, perspective warp, color jitter, simulated metallic foil glare, slight blur.
  - Held-out unseen validation (`n = 213` real strips, **100** classes, best epoch 16):
    - **Top-1 Accuracy:** `59.15%`
    - **Top-3 Accuracy:** `73.71%`
- **Hybrid Detector (`src/strip_detector.py`):**
  - Fuses **auto-rotating EasyOCR** + **7,891-drug RapidFuzz catalog** + **trained EfficientNet-B0** visual classifier.
  - Displays category, dosage form, active salt, parsed uses, common side effects (`Watch for:`), and typical meal guidance (auto-preselecting `Before meals` / `After meals`).
  - 7 real strip samples included in `samples/`: `Telma 40`, `Glycomet 500 SR`, `Ecosprin 75`, `Augmentin 625 Duo`, `Amaryl 1mg`, `PAN 40`, `Azithral 500`.

---

## Printed Prescription Benchmark (`eval/evaluate.py`, n = 24)

| Metric                                             | Raw OCR |  +CSV Fuzzy Fix  | Target |
| :------------------------------------------------- | :-----: | :--------------: | :----: |
| **CER**                                      |  1.95%  | **0.70%** |  < 4%  |
| **WER**                                      | 16.67% | **3.03%** |  < 7%  |
| **Field F1 (Drug / Strength / Freq / Meal)** |   —   | **100.0%** | ≥ 92% |

---

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

`12 passed in 31.24s` (including zero-leakage split check, trained checkpoint inference, and hybrid identification of all 4 real Indian strip photos).

---

## Team

- Shreyas Bhavsar
- Ayush Singh
