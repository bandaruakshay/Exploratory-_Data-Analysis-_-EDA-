Exploratory Data Analysis (EDA) Project

Purpose
- Analyze a dataset to uncover patterns, correlations, and key influencing factors.

Contents
- `requirements.txt` — Python dependencies
- `analyze.py` — CLI script to run an automated EDA on a CSV
- `report_template.md` — structured report template for findings
- `notebooks/EDA_instructions.md` — guided steps and notebook suggestions

Quick start
1. Create a virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

2. Run the analysis on a CSV:

```bash
python analyze.py --csv path/to/your/data.csv --output outputs --target TARGET_COLUMN
```

3. Open the generated images in the `outputs/` folder and fill the `report_template.md`.

What I can do next
- Run the analysis here if you provide a dataset
- Convert `analyze.py` into a Jupyter notebook
- Extend the script with more visualizations or automated report export
