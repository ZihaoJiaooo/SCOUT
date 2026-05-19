# SCOUT

**SCOUT** (Selection Core Output from Unified Two-stage framework) presents the core implementation of our two-stage hotel selection framework.

## Overview

This repository contains the core code for the two subsidiary models under our **two-stage framework**:

- **Scoring Model** — Evaluates and scores candidate hotels based on multi-dimensional features (static features, convolutional temporal features, and sequential features) with a pairwise learning-to-rank approach.
- **Truncation Model** — Determines the optimal cutoff point in the ranked candidate list using an attention-based truncation mechanism (AttnCut).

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

Demo versions of the training data (desensitized) are provided as CSV files in each model's directory:

- `ScoringModel/train_desensitized_filled.csv`
- `TruncationModel/train_desensitized.csv`

These files serve as references for the expected data format. You can construct your own training data following the same schema to adapt the models to your specific use case.

## Quick Start

Each model can be executed via its `run.py` entry point:

```bash
# Scoring Model
cd ScoringModel
python run.py --tables <input_table_path> --outputs <output_table_path>

# Truncation Model
cd TruncationModel
python run.py --tables <input_table_path> --outputs <output_table_path>
```

## Requirements

- Python 3.x
- PyTorch
- NumPy
- Pandas
