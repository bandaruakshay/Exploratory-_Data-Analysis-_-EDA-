EDA Notebook / Instructions

1. Create a new Jupyter notebook in this folder or open `analyze.py` for a script-based EDA.
2. Typical notebook sections:
   - Setup: imports, load dataset
   - Data overview: `df.head()`, `df.info()`, `df.describe()`
   - Missing values: `df.isnull().sum()` and visualizations
   - Univariate analysis: histograms, boxplots
   - Bivariate analysis: scatter plots, correlation matrix
   - Feature engineering ideas: encode categorical, fill missing
   - Modeling (optional): quick baseline model to check signal
3. Save figures to `outputs/` and draft your findings in `report_template.md`.

Useful snippets

Load data
```python
import pandas as pd
df = pd.read_csv('path/to/data.csv')
```

Plot correlation heatmap
```python
import seaborn as sns
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True)
```
