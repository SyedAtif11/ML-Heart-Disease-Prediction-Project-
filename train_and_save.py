# train_and_save.py
# Trains an SVM classifier on the Heart Disease dataset
# (model taken from the group mid-project)
# Saves model + scaler artifacts for the Flask webhook.

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ── 1. Load Dataset
print("=" * 55)
print("  Heart Disease Classifier — SVM Training")
print("  (Model from Group Mid-Project)")
print("=" * 55)

df = pd.read_csv("heart.csv")
print(f"\n[1] Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"    Target distribution:\n{df['target'].value_counts().to_string()}")

# ── 2. Preprocessing
print("\n[2] Preprocessing...")

FEATURE_COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs',
                'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']

X = df[FEATURE_COLS].values
y = df['target'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"    Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 3. Baseline SVM (same as mid-project baseline)
print("\n[3] Training Baseline SVM (Kernel=RBF, C=1.0) — from mid-project...")
svm_baseline = SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
svm_baseline.fit(X_train_scaled, y_train)
y_pred_base = svm_baseline.predict(X_test_scaled)

base_acc = accuracy_score(y_test, y_pred_base)
print(f"\n    --- Baseline SVM (Kernel=RBF, C=1.0) ---")
print(f"    Accuracy : {base_acc:.4f}")
print(classification_report(y_test, y_pred_base, target_names=["No Disease", "Heart Disease"]))

# ── 4. Tuned SVM (same as mid-project tuned)
print("[4] Training Tuned SVM (Kernel=linear, C=0.01) — from mid-project...")
svm_tuned = SVC(kernel='linear', C=0.01, probability=True, random_state=42)
svm_tuned.fit(X_train_scaled, y_train)
y_pred_tuned = svm_tuned.predict(X_test_scaled)

tuned_acc = accuracy_score(y_test, y_pred_tuned)
print(f"\n    --- Tuned SVM (Kernel=linear, C=0.01) ---")
print(f"    Accuracy : {tuned_acc:.4f}")
print(classification_report(y_test, y_pred_tuned, target_names=["No Disease", "Heart Disease"]))

# ── 5. Comparison Summary
print("=" * 55)
print("  Model Comparison")
print("=" * 55)
print(f"  Baseline SVM (RBF,    C=1.0)  accuracy : {base_acc:.4f}")
print(f"  Tuned    SVM (linear, C=0.01) accuracy : {tuned_acc:.4f}")
better = "Tuned" if tuned_acc >= base_acc else "Baseline"
print(f"  Best model : {better} SVM")

best_model = svm_tuned if tuned_acc >= base_acc else svm_baseline

# ── 6. Confusion Matrix Plot
cm = confusion_matrix(y_test, best_model.predict(X_test_scaled))
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["No Disease", "Heart Disease"],
            yticklabels=["No Disease", "Heart Disease"])
plt.title("Confusion Matrix — Best SVM")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
os.makedirs("artifacts", exist_ok=True)
plt.savefig("artifacts/confusion_matrix.png", dpi=150)
plt.close()
print("\n    Confusion matrix saved → artifacts/confusion_matrix.png")

# ── 7. Save Artifacts
joblib.dump(best_model, "artifacts/model.pkl")
joblib.dump(scaler,     "artifacts/scaler.pkl")
print("    model.pkl  saved → artifacts/model.pkl")
print("    scaler.pkl saved → artifacts/scaler.pkl")
print("\n[DONE] Training complete.")
