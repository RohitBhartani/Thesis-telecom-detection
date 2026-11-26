import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import time, json, os

RANDOM_STATE = 42
OUT = {}

final_df = pd.read_csv("Final_Thesis_Dataset.csv")
OUT['initial_shape'] = list(final_df.shape)

# --- Section 3: Data quality checks ---
OUT['null_total'] = int(final_df.isnull().sum().sum())
n_inf = int(np.isinf(final_df.select_dtypes(include=[np.number])).sum().sum())
OUT['inf_total'] = n_inf
final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
final_df.dropna(inplace=True)
OUT['shape_after_inf_dropna'] = list(final_df.shape)

# --- Section 4: duplicate removal BEFORE split ---
dup_count = int(final_df.duplicated().sum())
OUT['duplicates_found'] = dup_count
final_df = final_df.drop_duplicates().reset_index(drop=True)
OUT['shape_after_dedup'] = list(final_df.shape)
OUT['class_counts_after_dedup'] = final_df['Label'].value_counts().to_dict()

# --- Section 5: label encoding ---
from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
final_df['Label'] = le.fit_transform(final_df['Label'])
OUT['label_mapping'] = {int(i): label for i, label in enumerate(le.classes_)}

# --- Section 6/7: split ---
X = final_df.drop('Label', axis=1)
y = final_df['Label']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
)
OUT['train_shape'] = list(X_train.shape)
OUT['test_shape'] = list(X_test.shape)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --- Section 8: models (DT, RF, LR now; SVM in separate script due to runtime) ---
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

start = time.time()
dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
dt.fit(X_train, y_train)
dt_train_time = time.time() - start

start = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
rf_train_time = time.time() - start

start = time.time()
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
lr_train_time = time.time() - start

OUT['train_time'] = {'dt': dt_train_time, 'rf': rf_train_time, 'lr': lr_train_time}

# feature importance
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=False)
OUT['top10_importance'] = importance.head(10).to_dict('records')

# predictions
dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)
lr_pred = lr.predict(X_test_scaled)

from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

OUT['classification_report'] = {
    'dt': classification_report(y_test, dt_pred, target_names=le.classes_, output_dict=True),
    'rf': classification_report(y_test, rf_pred, target_names=le.classes_, output_dict=True),
    'lr': classification_report(y_test, lr_pred, target_names=le.classes_, output_dict=True),
}

OUT['accuracy'] = {
    'dt': accuracy_score(y_test, dt_pred),
    'rf': accuracy_score(y_test, rf_pred),
    'lr': accuracy_score(y_test, lr_pred),
}
OUT['f1_macro'] = {
    'dt': f1_score(y_test, dt_pred, average='macro'),
    'rf': f1_score(y_test, rf_pred, average='macro'),
    'lr': f1_score(y_test, lr_pred, average='macro'),
}

# latency
def measure_inference_latency(model, X_input, n_repeats=5):
    times = []
    for _ in range(n_repeats):
        s = time.perf_counter()
        model.predict(X_input)
        times.append(time.perf_counter() - s)
    avg_batch = np.mean(times)
    per_sample_ms = (avg_batch / len(X_input)) * 1000
    return avg_batch, per_sample_ms

lat = {}
for name, model, X_in in [("dt", dt, X_test), ("rf", rf, X_test), ("lr", lr, X_test_scaled)]:
    b, p = measure_inference_latency(model, X_in)
    lat[name] = {'batch_s': b, 'per_flow_ms': p, 'throughput_flows_per_sec': len(X_test) / b}
OUT['latency'] = lat

# confusion matrix RF
cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("fig_rf_confusion_matrix.png", dpi=150)
plt.close()

# class distribution figure (after dedup) - reuse
plt.figure(figsize=(10,6))
top10 = importance.head(10)
plt.barh(top10['Feature'], top10['Importance'])
plt.title("Top 10 Important Features (Random Forest)")
plt.xlabel("Importance Score")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("fig_feature_importance.png", dpi=150)
plt.close()

plt.figure(figsize=(8,5))
models_list = ['Decision Tree', 'Random Forest', 'Logistic Regression']
accs = [OUT['accuracy']['dt']*100, OUT['accuracy']['rf']*100, OUT['accuracy']['lr']*100]
bars = plt.bar(models_list, accs)
plt.ylabel("Accuracy (%)"); plt.xlabel("Machine Learning Models")
plt.title("Model Accuracy Comparison (post-dedup, held-out test set)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2, h, f'{h:.2f}%', ha='center')
plt.ylim(0, 105)
plt.tight_layout()
plt.savefig("fig_accuracy_comparison.png", dpi=150)
plt.close()

# --- Section 11: Isolation Forest ---
from sklearn.ensemble import IsolationForest

benign_mask_train = (y_train == le.transform(['BENIGN'])[0])
X_train_benign = X_train[benign_mask_train]

iso = IsolationForest(n_estimators=200, contamination='auto', random_state=RANDOM_STATE)
iso.fit(X_train_benign)

iso_pred_raw = iso.predict(X_test)
iso_pred_binary = np.where(iso_pred_raw == -1, 1, 0)
y_test_binary = np.where(y_test == le.transform(['BENIGN'])[0], 0, 1)

OUT['iso_forest_report'] = classification_report(y_test_binary, iso_pred_binary, target_names=['Normal','Anomalous'], output_dict=True)

cm_iso = confusion_matrix(y_test_binary, iso_pred_binary)
plt.figure(figsize=(5,4))
sns.heatmap(cm_iso, annot=True, fmt='d', cmap='Oranges', xticklabels=['Normal','Anomalous'], yticklabels=['Normal','Anomalous'])
plt.title("Isolation Forest — Binary Anomaly Detection")
plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout()
plt.savefig("fig_iso_confusion_matrix.png", dpi=150)
plt.close()

rf_pred_binary = np.where(rf_pred == le.transform(['BENIGN'])[0], 0, 1)
OUT['rf_binary_report'] = classification_report(y_test_binary, rf_pred_binary, target_names=['Normal','Anomalous'], output_dict=True)

# save intermediates needed for SVM script
np.save("X_train.npy", X_train.values)
np.save("X_test.npy", X_test.values)
np.save("X_train_scaled.npy", X_train_scaled)
np.save("X_test_scaled.npy", X_test_scaled)
np.save("y_train.npy", y_train.values)
np.save("y_test.npy", y_test.values)
with open("classes.json","w") as f:
    json.dump(list(le.classes_), f)

with open("results_partial.json", "w") as f:
    json.dump(OUT, f, indent=2, default=str)

print("DONE")
print(json.dumps({k: OUT[k] for k in ['initial_shape','null_total','inf_total','shape_after_inf_dropna','duplicates_found','shape_after_dedup','train_shape','test_shape','accuracy','f1_macro','train_time']}, indent=2))
