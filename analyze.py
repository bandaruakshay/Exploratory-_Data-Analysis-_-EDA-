import argparse
import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, accuracy_score

sns.set(style="whitegrid")


def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path)


def save_fig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def basic_summary(df):
    return {
        'shape': df.shape,
        'dtypes': df.dtypes.apply(lambda x: x.name).to_dict(),
        'missing_values': df.isnull().sum().to_dict(),
        'describe': df.describe(include='all').to_dict()
    }


def plot_missing(df, out):
    miss = df.isnull().mean() * 100
    miss = miss[miss > 0].sort_values(ascending=False)
    if miss.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, max(4, len(miss) * 0.3)))
    sns.barplot(x=miss.values, y=miss.index, palette='viridis', ax=ax)
    ax.set_xlabel('Percent missing')
    ax.set_title('Missing values (%) by column')
    path = os.path.join(out, 'missing_values.png')
    save_fig(fig, path)
    return path


def plot_correlations(df, out):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] < 2:
        return None
    corr = num.corr()
    fig, ax = plt.subplots(figsize=(min(14, corr.shape[0]), min(12, corr.shape[0])))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
    path = os.path.join(out, 'correlation_heatmap.png')
    save_fig(fig, path)
    return path, corr


def plot_distributions(df, out, max_features=10):
    num = df.select_dtypes(include=[np.number])
    paths = []
    for i, col in enumerate(num.columns[:max_features]):
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.histplot(num[col].dropna(), kde=True, ax=ax)
        ax.set_title(col)
        path = os.path.join(out, f'dist_{i}_{col}.png')
        save_fig(fig, path)
        paths.append(path)
    return paths


def pairplot_small(df, out, max_vars=6):
    num = df.select_dtypes(include=[np.number])
    if num.shape[1] > max_vars:
        return None
    path = os.path.join(out, 'pairplot.png')
    g = sns.pairplot(num.dropna())
    g.fig.tight_layout()
    g.fig.savefig(path, dpi=150)
    plt.close('all')
    return path


def feature_importance(df, target, out):
    df2 = df.copy()
    df2 = df2.select_dtypes(include=[np.number])
    if target not in df2.columns:
        return None
    X = df2.drop(columns=[target]).fillna(0)
    y = df2[target].fillna(0)
    if X.shape[1] == 0:
        return None
    task = 'regression' if pd.api.types.is_float_dtype(y) or y.nunique() > 10 else 'classification'
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        if task == 'regression':
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = r2_score(y_test, preds)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = accuracy_score(y_test, preds)
        importances = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
        fig, ax = plt.subplots(figsize=(8, max(4, len(importances) * 0.3)))
        sns.barplot(x=importances.values, y=importances.index, ax=ax)
        ax.set_title(f'Feature importances ({task}) — score: {score:.3f}')
        path = os.path.join(out, 'feature_importances.png')
        save_fig(fig, path)
        return path, score, importances.to_dict()
    except Exception:
        return None


def top_correlations(corr, n=10):
    if corr is None:
        return []
    corr_vals = corr.abs().unstack().reset_index()
    corr_vals.columns = ['var1', 'var2', 'corr']
    corr_vals = corr_vals[corr_vals['var1'] != corr_vals['var2']]
    corr_vals = corr_vals.drop_duplicates(subset=['corr']).sort_values('corr', ascending=False)
    return corr_vals.head(n).to_dict(orient='records')


def run(csv_path, out, target=None):
    ensure_dir(out)
    df = pd.read_csv(csv_path)
    summary = basic_summary(df)
    missing_path = plot_missing(df, out)
    corr_result = plot_correlations(df, out)
    corr_path = None
    corr = None
    if corr_result:
        corr_path, corr = corr_result
    dists = plot_distributions(df, out)
    pair = pairplot_small(df, out)
    fi = None
    if target:
        fi = feature_importance(df, target, out)
    report = {
        'summary': summary,
        'missing_path': missing_path,
        'correlation_heatmap': corr_path,
        'top_correlations': top_correlations(corr),
        'distribution_plots': dists,
        'pairplot': pair,
        'feature_importance': fi
    }
    with open(os.path.join(out, 'eda_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2, default=str)
    print('EDA complete. Outputs written to', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run an automated EDA on a CSV file')
    parser.add_argument('--csv', required=True, help='Path to CSV file')
    parser.add_argument('--output', default='outputs', help='Output directory')
    parser.add_argument('--target', help='Optional target column for feature importance')
    args = parser.parse_args()
    run(args.csv, args.output, args.target)
