# kaggle-TMDB_box_office_prediction

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import LabelEncoder
import warnings
import zipfile
import os
warnings.filterwarnings('ignore')

def find_files(base="/kaggle/input"):
    train_path = test_path = sample_path = None
    for root, _, files in os.walk(base):
        fl = {f.lower(): f for f in files}

        # ✅ FIXED: Removed wrong "/" in dictionary keys
        if "train.csv" in fl:
            train_path = os.path.join(root, fl["train.csv"])
        elif "train.csv.zip" in fl:
            train_path = os.path.join(root, fl["train.csv.zip"])

        if "test.csv" in fl:
            test_path = os.path.join(root, fl["test.csv"])
        elif "test.csv.zip" in fl:
            test_path = os.path.join(root, fl["test.csv.zip"])

        if "sample_submission.csv" in fl:
            sample_path = os.path.join(root, fl["sample_submission.csv"])

        if train_path and test_path and sample_path:
            break

    if not (train_path and test_path and sample_path):
        raise FileNotFoundError(
            "❌ train.csv(.zip), test.csv(.zip), or sample_submission.csv not found inside /kaggle/input."
        )

    return train_path, test_path, sample_path


def read_csv_file(path):
    """Reads a CSV file (supports both normal and zipped formats)."""
    if path.lower().endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            csvs = [n for n in zf.namelist() if n.lower().endswith(".csv")]
            if not csvs:
                raise FileNotFoundError(f"No CSV file found in zip archive: {path}")
            with zf.open(csvs[0]) as f:
                return pd.read_csv(f)
    else:
        return pd.read_csv(path)


try:
    TRAIN_PATH, TEST_PATH, SAMPLE_PATH = find_files()
    train = read_csv_file(TRAIN_PATH)
    test = read_csv_file(TEST_PATH)
    submission = read_csv_file(SAMPLE_PATH)

    print("✅ Data Loaded Successfully!")
    print("Train shape:", train.shape)
    print("Test shape:", test.shape)
    print("\nTrain columns:", train.columns.tolist())

  

    def parse_json_column(df, column):
        """Extracts 'name' values from JSON-like column strings."""
        try:
            return df[column].apply(lambda x: [d['name'] for d in json.loads(x.replace("'", '"'))]
                                    if pd.notna(x) else [])
        except:
            return df[column].apply(lambda x: [])

    json_cols = [
        'genres', 'production_companies', 'production_countries',
        'spoken_languages', 'Keywords', 'cast', 'crew'
    ]

    for col in json_cols:
        if col in train.columns:
            train[col] = parse_json_column(train, col)
            test[col] = parse_json_column(test, col)

    # Feature engineering
    def feature_engineering(df):
        df['num_genres'] = df['genres'].apply(len)
        df['num_companies'] = df['production_companies'].apply(len)
        df['num_countries'] = df['production_countries'].apply(len)
        df['num_languages'] = df['spoken_languages'].apply(len)
        df['has_homepage'] = df['homepage'].notnull().astype(int)
        df['is_tagline_present'] = df['tagline'].notnull().astype(int)
        df['is_overview_present'] = df['overview'].notnull().astype(int)
        df['runtime'] = df['runtime'].fillna(df['runtime'].median())
        df['release_date'] = pd.to_datetime(df['release_date'], errors='coerce')
        df['release_year'] = df['release_date'].dt.year
        df['release_month'] = df['release_date'].dt.month
        df['release_day'] = df['release_date'].dt.day
        df['belongs_to_collection'] = df['belongs_to_collection'].notnull().astype(int)
        df['log_budget'] = np.log1p(df['budget'])
        return df

    train = feature_engineering(train)
    test = feature_engineering(test)



    plt.figure(figsize=(8, 5))
    sns.histplot(train['revenue'], bins=50, kde=True, color='teal')
    plt.title("Distribution of Movie Revenue")
    plt.xlabel("Revenue")
    plt.ylabel("Count")
    plt.show()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(x='budget', y='revenue', data=train, alpha=0.6)
    plt.title("Budget vs Revenue")
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel("Budget (log)")
    plt.ylabel("Revenue (log)")
    plt.show()

    plt.figure(figsize=(10, 5))
    sns.boxplot(x='belongs_to_collection', y='revenue', data=train)
    plt.title("Revenue by Belongs to Collection")
    plt.show()


    target = 'revenue'
    train['log_revenue'] = np.log1p(train[target])

    # Fill missing values
    train.fillna(-999, inplace=True)
    test.fillna(-999, inplace=True)

    drop_cols = [
        'id', 'imdb_id', 'poster_path', 'homepage', 'overview', 'tagline',
        'status', 'title', 'original_title', 'release_date'
    ]
    train = train.drop(columns=[c for c in drop_cols if c in train.columns])
    test = test.drop(columns=[c for c in drop_cols if c in test.columns])

    # Encode categorical columns
    cat_cols = train.select_dtypes(include='object').columns
    for col in cat_cols:
        le = LabelEncoder()
        full_data = pd.concat([train[col], test[col]], axis=0).astype(str)
        le.fit(full_data)
        train[col] = le.transform(train[col].astype(str))
        test[col] = le.transform(test[col].astype(str))

    X = train.drop(['revenue', 'log_revenue'], axis=1)
    y = train['log_revenue']


    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    models = []
    oof = np.zeros(len(train))
    preds = np.zeros(len(test))

    for fold, (tr_idx, val_idx) in enumerate(kf.split(X, y)):
        print(f"\n===== Fold {fold + 1} =====")
        X_train, X_val = X.iloc[tr_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[tr_idx], y.iloc[val_idx]

        lgb_train = lgb.Dataset(X_train, y_train)
        lgb_val = lgb.Dataset(X_val, y_val)

        params = {
            'objective': 'regression',
            'metric': 'rmse',
            'learning_rate': 0.03,
            'num_leaves': 31,
            'max_depth': -1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'n_estimators': 3000,
            'random_state': 42
        }

        model = lgb.train(
            params,
            lgb_train,
            valid_sets=[lgb_train, lgb_val],
            callbacks=[
                lgb.early_stopping(stopping_rounds=200),
                lgb.log_evaluation(500)
            ]
        )

        oof[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
        preds += model.predict(test, num_iteration=model.best_iteration) / kf.n_splits
        models.append(model)

        rmse = mean_squared_error(y_val, oof[val_idx], squared=False)
        print(f"Fold {fold + 1} RMSE: {rmse:.4f}")

    cv_rmse = mean_squared_error(y, oof, squared=False)
    print(f"\n✅ Overall CV RMSE: {cv_rmse:.4f}")


    importances = pd.DataFrame({
        'feature': X.columns,
        'importance': np.mean([model.feature_importance() for model in models], axis=0)
    }).sort_values(by='importance', ascending=False)

    plt.figure(figsize=(10, 8))
    sns.barplot(y='feature', x='importance', data=importances.head(20), palette='mako')
    plt.title("Top 20 Feature Importances (LightGBM)")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.show()


    submission['revenue'] = np.expm1(preds)
    submission.to_csv("submission.csv", index=False)
    print("\n🎉 submission.csv has been created successfully!")

except FileNotFoundError as e:
    print(e)
