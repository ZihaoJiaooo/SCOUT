# SCOUT

**SCOUT** presents the core implementation of our two-stage hotel selection framework.

## Overview

This repository contains the core code for the two subsidiary models under our **two-stage framework**:

- **Scoring Model** — Evaluates and scores candidate hotels based on multi-dimensional features (static features, convolutional temporal features, and sequential features) with a pairwise learning-to-rank approach.
- **Truncation Model** — Determines the optimal cutoff point in the ranked candidate list using an attention-based truncation mechanism.

## Repository Structure

```
.
├── ScoringModel/
│   ├── data_processing.py      # Data preprocessing and DataLoader construction
│   ├── scoring_model.py        # Scoring model architecture
│   ├── training.py             # Model training logic
│   ├── predicting.py           # Inference and result output
│   ├── odps_io.py              # ODPS data I/O interface
│   ├── utils.py                # Utility functions
│   ├── run.py                  # Main entry point
│   └── train_desensitized_filled.csv   # Demo training data (desensitized)
│
├── TruncationModel/
│   ├── data_processing.py      # Data preprocessing and DataLoader construction
│   ├── truncation_model.py     # Truncation model architecture (AttnCut)
│   ├── training.py             # Model training logic
│   ├── predicting.py           # Inference and result output
│   ├── odps_io.py              # ODPS data I/O interface
│   ├── utils.py                # Utility functions
│   ├── run.py                  # Main entry point
│   └── train_desensitized.csv  # Demo training data (desensitized)
│
└── README.md
```

## Training Data

Demo versions of the training data (desensitized and truncated) are provided as CSV files in each model's directory:

- `ScoringModel/train_desensitized_filled.csv`
- `TruncationModel/train_desensitized.csv`

> **Note:** As the original training data involves proprietary business data, we have applied **key-field desensitization** and **volume reduction** (i.e., only a subset of the full dataset is provided). These CSV files are intended solely to **demonstrate the expected data schema and format**. Due to desensitization and reduction, certain inter-sample dependencies (e.g., competitive hotel relationships) have been disrupted. As a result, the demo data **cannot** be used to directly run the training pipeline. Please construct your own training data following the same schema to adapt the models to your specific use case.

## Usage

Each model can be executed via its `run.py` entry point:

```bash
# Scoring Model
cd ScoringModel
python run.py --tables <input_table_path> --outputs <output_table_path>

# Truncation Model
cd TruncationModel
python run.py --tables <input_table_path> --outputs <output_table_path>
```

Please prepare your own training data according to the schema shown in the demo CSV files before running the pipeline.

## Requirements

- Python 3.x
- PyTorch
- NumPy
- Pandas
