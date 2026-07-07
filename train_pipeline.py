"""
Multi-Disease Prediction System
Dataset Generation → Preprocessing → Feature Selection → Model Training → Saving
"""

import numpy as np
import pandas as pd
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from scipy import stats

np.random.seed(42)
N = 1200

os.makedirs("datasets", exist_ok=True)
os.makedirs("models",   exist_ok=True)

# ══════════════════════════════════════════════════════════════════
# 1. DATASET GENERATORS
# ══════════════════════════════════════════════════════════════════

def generate_heart_disease(n=N):
    age       = np.random.randint(29, 77, n)
    sex       = np.random.choice([0, 1], n)
    cp        = np.random.choice([0, 1, 2, 3], n)
    trestbps  = np.random.normal(131, 17, n).clip(94, 200).astype(int)
    chol      = np.random.normal(246, 52, n).clip(126, 564).astype(int)
    fbs       = np.random.choice([0, 1], n, p=[0.85, 0.15])
    restecg   = np.random.choice([0, 1, 2], n)
    thalach   = np.random.normal(150, 23, n).clip(71, 202).astype(int)
    exang     = np.random.choice([0, 1], n, p=[0.67, 0.33])
    oldpeak   = np.random.exponential(1.0, n).clip(0, 6.2).round(1)
    slope     = np.random.choice([0, 1, 2], n)
    ca        = np.random.choice([0, 1, 2, 3], n)
    thal      = np.random.choice([1, 2, 3], n)

    risk = (
        (age > 55).astype(int) * 2 +
        (chol > 240).astype(int) +
        (trestbps > 140).astype(int) +
        exang * 2 +
        (oldpeak > 2).astype(int) +
        (cp == 0).astype(int) * 2 +
        ca
    )
    target = (risk + np.random.normal(0, 1.2, n) > 5).astype(int)

    df = pd.DataFrame({
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps,
        'chol': chol, 'fbs': fbs, 'restecg': restecg, 'thalach': thalach,
        'exang': exang, 'oldpeak': oldpeak, 'slope': slope, 'ca': ca,
        'thal': thal, 'target': target
    })
    # Inject ~5% missings
    for col in ['chol', 'trestbps', 'thalach']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
    return df


def generate_liver_cirrhosis(n=N):
    age        = np.random.randint(20, 80, n)
    sex        = np.random.choice(['Male', 'Female'], n)
    tot_bili   = np.random.exponential(1.5, n).clip(0.3, 28).round(2)
    dir_bili   = (tot_bili * np.random.uniform(0.2, 0.6, n)).round(2)
    alk_phos   = np.random.normal(290, 120, n).clip(63, 2110).astype(int)
    alt        = np.random.normal(40, 30, n).clip(7, 300).astype(int)
    ast        = np.random.normal(48, 35, n).clip(10, 330).astype(int)
    tot_prot   = np.random.normal(6.5, 0.9, n).clip(2.7, 9.6).round(1)
    albumin    = np.random.normal(3.3, 0.6, n).clip(0.9, 5.5).round(1)
    ag_ratio   = np.random.normal(1.0, 0.3, n).clip(0.3, 2.8).round(2)

    risk = (
        (tot_bili > 3).astype(int) * 2 +
        (alt > 56).astype(int) +
        (ast > 40).astype(int) +
        (albumin < 3.5).astype(int) * 2 +
        (alk_phos > 147).astype(int) +
        (ag_ratio < 1.0).astype(int)
    )
    target = (risk + np.random.normal(0, 1.2, n) > 4).astype(int)

    df = pd.DataFrame({
        'age': age, 'sex': sex,
        'total_bilirubin': tot_bili, 'direct_bilirubin': dir_bili,
        'alkaline_phosphotase': alk_phos,
        'alamine_aminotransferase': alt,
        'aspartate_aminotransferase': ast,
        'total_proteins': tot_prot, 'albumin': albumin,
        'albumin_globulin_ratio': ag_ratio, 'target': target
    })
    for col in ['albumin', 'total_proteins', 'albumin_globulin_ratio']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
    return df


def generate_diabetes(n=N):
    pregnancies = np.random.randint(0, 17, n)
    glucose     = np.random.normal(121, 32, n).clip(44, 199).astype(int)
    bp          = np.random.normal(69, 19, n).clip(24, 122).astype(int)
    skin_thick  = np.random.normal(21, 16, n).clip(7, 99).astype(int)
    insulin     = np.random.exponential(79, n).clip(14, 846).astype(int)
    bmi         = np.random.normal(32, 7, n).clip(18.0, 67.0).round(1)
    dpf         = np.random.exponential(0.47, n).clip(0.08, 2.42).round(3)
    age         = np.random.randint(21, 81, n)

    risk = (
        (glucose > 140).astype(int) * 3 +
        (bmi > 30).astype(int) * 2 +
        (age > 45).astype(int) +
        (pregnancies > 4).astype(int) +
        (dpf > 0.5).astype(int) +
        (insulin > 140).astype(int)
    )
    target = (risk + np.random.normal(0, 1.2, n) > 5).astype(int)

    df = pd.DataFrame({
        'pregnancies': pregnancies, 'glucose': glucose,
        'blood_pressure': bp, 'skin_thickness': skin_thick,
        'insulin': insulin, 'bmi': bmi,
        'diabetes_pedigree_function': dpf, 'age': age, 'target': target
    })
    for col in ['glucose', 'bmi', 'insulin']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
    return df


def generate_kidney_disease(n=N):
    age      = np.random.randint(2, 90, n)
    bp       = np.random.normal(76, 14, n).clip(50, 180).astype(int)
    sg       = np.random.choice([1.005, 1.010, 1.015, 1.020, 1.025], n)
    al       = np.random.choice([0,1,2,3,4,5], n, p=[0.55,0.20,0.12,0.07,0.04,0.02])
    su       = np.random.choice([0,1,2,3,4,5], n, p=[0.65,0.15,0.10,0.05,0.03,0.02])
    rbc      = np.random.choice(['normal','abnormal'], n, p=[0.60,0.40])
    pc       = np.random.choice(['normal','abnormal'], n, p=[0.55,0.45])
    bgr      = np.random.normal(148, 73, n).clip(70, 490).astype(int)
    bu       = np.random.normal(57, 50, n).clip(1.5, 391).round(1)
    sc       = np.random.exponential(2.0, n).clip(0.4, 76).round(2)
    hemo     = np.random.normal(12.5, 2.9, n).clip(3.1, 17.8).round(1)
    pcv      = np.random.normal(38, 9, n).clip(9, 54).astype(int)
    wbcc     = np.random.normal(8406, 2992, n).clip(3800, 26400).astype(int)
    rbcc     = np.random.normal(4.7, 1.0, n).clip(2.1, 8.0).round(2)
    htn      = np.random.choice(['yes','no'], n, p=[0.45,0.55])
    dm       = np.random.choice(['yes','no'], n, p=[0.35,0.65])
    appet    = np.random.choice(['good','poor'], n, p=[0.55,0.45])

    risk = (
        (sc > 1.2).astype(int) * 3 +
        (hemo < 12).astype(int) * 2 +
        (al > 1).astype(int) * 2 +
        (htn == 'yes').astype(int) +
        (bu > 40).astype(int) +
        (bp > 90).astype(int)
    )
    target = (risk + np.random.normal(0, 1.5, n) > 5).astype(int)

    df = pd.DataFrame({
        'age': age, 'blood_pressure': bp, 'specific_gravity': sg,
        'albumin': al, 'sugar': su,
        'red_blood_cells': rbc, 'pus_cell': pc,
        'blood_glucose_random': bgr, 'blood_urea': bu,
        'serum_creatinine': sc, 'haemoglobin': hemo,
        'packed_cell_volume': pcv, 'white_blood_cell_count': wbcc,
        'red_blood_cell_count': rbcc, 'hypertension': htn,
        'diabetes_mellitus': dm, 'appetite': appet, 'target': target
    })
    for col in ['blood_pressure', 'haemoglobin', 'serum_creatinine', 'blood_urea']:
        df.loc[df.sample(frac=0.05).index, col] = np.nan
    return df


# ══════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ══════════════════════════════════════════════════════════════════

def preprocess(df, disease_name):
    print(f"\n{'─'*60}")
    print(f"  Preprocessing: {disease_name}")
    print(f"{'─'*60}")
    print(f"  Raw shape              : {df.shape}")
    print(f"  Missing values (total) : {df.isnull().sum().sum()}")

    # Drop duplicates
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"  Duplicates removed     : {before - len(df)}")

    X = df.drop('target', axis=1)
    y = df['target']

    # Encode categorical columns
    cat_cols = X.select_dtypes(include='object').columns.tolist()
    le_map = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        le_map[col] = le
    if cat_cols:
        print(f"  Encoded categoricals   : {cat_cols}")

    # Impute missing (median strategy)
    num_cols = X.select_dtypes(include=np.number).columns
    imp = SimpleImputer(strategy='median')
    X[num_cols] = imp.fit_transform(X[num_cols])
    print(f"  Missing after impute   : {X.isnull().sum().sum()}")

    # Outlier removal via Z-score |z| > 3
    z_scores = np.abs(stats.zscore(X[num_cols]))
    mask = (z_scores < 3).all(axis=1)
    removed = (~mask).sum()
    X = X[mask].reset_index(drop=True)
    y = y[mask].reset_index(drop=True)
    print(f"  Outliers removed       : {removed}")

    # Feature correlation filter — drop if |r| > 0.90 with another feature
    corr_matrix = X.corr().abs()
    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )
    drop_cols = [c for c in upper_tri.columns if any(upper_tri[c] > 0.90)]
    if drop_cols:
        X = X.drop(columns=drop_cols)
        print(f"  High-corr cols dropped : {drop_cols}")
    print(f"  Final features         : {list(X.columns)}")

    # Scale
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns)

    print(f"  Class balance (0/1)    : {(y==0).sum()} / {(y==1).sum()}")
    return X_scaled, y, scaler, list(X.columns)


# ══════════════════════════════════════════════════════════════════
# 3. MODEL TRAINING + EVALUATION
# ══════════════════════════════════════════════════════════════════

def train_and_evaluate(X, y, disease_name):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    print(f"\n  Train: {len(X_train)}   Test: {len(X_test)}")

    models = {
        "Logistic Regression" : LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest"       : RandomForestClassifier(n_estimators=200, random_state=42),
        "Decision Tree"       : DecisionTreeClassifier(max_depth=7, random_state=42),
        "SVM"                 : SVC(probability=True, kernel='rbf', random_state=42),
    }

    results   = {}
    best_acc  = 0.0
    best_name = ""
    best_model = None

    print(f"\n  {'Model':<24} Train Acc   Test Acc")
    print(f"  {'─'*50}")
    for name, m in models.items():
        m.fit(X_train, y_train)
        tr_acc = accuracy_score(y_train, m.predict(X_train))
        te_acc = accuracy_score(y_test,  m.predict(X_test))
        results[name] = round(te_acc * 100, 2)
        flag = " ◄" if te_acc > best_acc else ""
        print(f"  {name:<24} {tr_acc*100:6.2f}%    {te_acc*100:6.2f}%{flag}")
        if te_acc > best_acc:
            best_acc   = te_acc
            best_name  = name
            best_model = m

    print(f"\n  ★ Best model : {best_name}  ({best_acc*100:.2f}%)")
    print(f"\n  Classification Report [{best_name}]")
    print(classification_report(y_test, best_model.predict(X_test),
                                target_names=["No Disease", "Disease"]))
    return best_model, best_name, results


# ══════════════════════════════════════════════════════════════════
# 4. MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════

PIPELINE = {
    "Heart Disease"   : ("heart",    generate_heart_disease),
    "Liver Cirrhosis" : ("liver",    generate_liver_cirrhosis),
    "Diabetes"        : ("diabetes", generate_diabetes),
    "Kidney Disease"  : ("kidney",   generate_kidney_disease),
}

accuracy_summary = {}

for disease, (key, gen_fn) in PIPELINE.items():
    print(f"\n{'═'*60}")
    print(f"  ► {disease}")
    print(f"{'═'*60}")

    # Generate & save raw CSV
    df = gen_fn()
    raw_path = f"datasets/{key}_disease.csv"
    df.to_csv(raw_path, index=False)
    print(f"  Raw dataset saved      : {raw_path}  ({df.shape})")

    # Preprocess
    X, y, scaler, features = preprocess(df, disease)

    # Save clean CSV
    clean_df = X.copy()
    clean_df['target'] = y.values
    clean_path = f"datasets/{key}_disease_clean.csv"
    clean_df.to_csv(clean_path, index=False)

    # Train
    best_model, best_name, results = train_and_evaluate(X, y, disease)

    # Persist artefacts
    with open(f"models/{key}_model.pkl",    "wb") as f: pickle.dump(best_model, f)
    with open(f"models/{key}_scaler.pkl",   "wb") as f: pickle.dump(scaler, f)
    with open(f"models/{key}_features.pkl", "wb") as f: pickle.dump(features, f)

    print(f"\n  Saved → models/{key}_model.pkl | _scaler.pkl | _features.pkl")
    accuracy_summary[disease] = {"best": best_name, "results": results}

# ══════════════════════════════════════════════════════════════════
# 5. FINAL SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════
print("\n\n" + "═"*70)
print("  ACCURACY SUMMARY  (Test Set)")
print("═"*70)
header = f"  {'Disease':<22} {'Logistic Reg':>14} {'Random Forest':>14} {'Decision Tree':>14} {'SVM':>8}   Best"
print(header)
print("  " + "─"*66)
for disease, info in accuracy_summary.items():
    r = info["results"]
    row = (f"  {disease:<22}"
           f" {r.get('Logistic Regression',0):>13.2f}%"
           f" {r.get('Random Forest',0):>13.2f}%"
           f" {r.get('Decision Tree',0):>13.2f}%"
           f" {r.get('SVM',0):>7.2f}%"
           f"   ★ {info['best']}")
    print(row)

print("\n✅  Pipeline complete — all datasets and models saved.\n")
print("   datasets/  → raw + clean CSVs for each disease")
print("   models/    → .pkl model, scaler, features per disease")
print("\nTo launch the UI:")
print("   streamlit run app.py")