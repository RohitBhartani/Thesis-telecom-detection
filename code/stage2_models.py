import numpy as np, pandas as pd, json, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

RANDOM_STATE = 42
t0 = time.time()

X_train = np.load("X_train.npy")
X_test = np.load("X_test.npy")
X_train_scaled = np.load("X_train_scaled.npy")
X_test_scaled = np.load("X_test_scaled.npy")
y_train = np.load("y_train.npy")
y_test = np.load("y_test.npy")
feature_names = json.load(open("feature_names.json"))
classes = json.load(open("classes.json"))

OUT = json.load(open("results_stage1.json"))

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

start = time.time(); dt = DecisionTreeClassifier(random_state=RANDOM_STATE); dt.fit(X_train, y_train); dt_train_time = time.time()-start
start = time.time(); rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE); rf.fit(X_train, y_train); rf_train_time = time.time()-start
start = time.time(); lr = LogisticRegression(max_iter=1000); lr.fit(X_train_scaled, y_train); lr_train_time = time.time()-start

OUT['train_time'] = {'dt': dt_train_time, 'rf': rf_train_time, 'lr': lr_train_time}
print("Trained DT/RF/LR in", time.time()-t0, "s")

importance = pd.DataFrame({'Feature': feature_names, 'Importance': rf.feature_importances_}).sort_values('Importance', ascending=False)
OUT['top10_importance'] = importance.head(10).to_dict('records')

dt_pred = dt.predict(X_test)
rf_pred = rf.predict(X_test)
lr_pred = lr.predict(X_test_scaled)

from sklearn.metrics import classification_report, accuracy_score, f1_score, confusion_matrix

OUT['classification_report'] = {
    'dt': classification_report(y_test, dt_pred, target_names=classes, output_dict=True),
    'rf': classification_report(y_test, rf_pred, target_names=classes, output_dict=True),
    'lr': classification_report(y_test, lr_pred, target_names=classes, output_dict=True),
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

def measure_inference_latency(model, X_input, n_repeats=5):
    times = []
    for _ in range(n_repeats):
        s = time.perf_counter(); model.predict(X_input); times.append(time.perf_counter()-s)
    avg_batch = np.mean(times)
    return avg_batch, (avg_batch/len(X_input))*1000

lat = {}
for name, model, X_in in [("dt", dt, X_test), ("rf", rf, X_test), ("lr", lr, X_test_scaled)]:
    b, p = measure_inference_latency(model, X_in)
    lat[name] = {'batch_s': b, 'per_flow_ms': p, 'throughput_flows_per_sec': len(X_test)/b}
OUT['latency'] = lat

cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(10,8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
plt.title("Random Forest Confusion Matrix"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("fig_rf_confusion_matrix.png", dpi=150); plt.close()

top10 = importance.head(10)
plt.figure(figsize=(10,6))
plt.barh(top10['Feature'], top10['Importance'])
plt.title("Top 10 Important Features (Random Forest)"); plt.xlabel("Importance Score")
plt.gca().invert_yaxis(); plt.tight_layout(); plt.savefig("fig_feature_importance.png", dpi=150); plt.close()

plt.figure(figsize=(8,5))
models_list = ['Decision Tree', 'Random Forest', 'Logistic Regression']
accs = [OUT['accuracy']['dt']*100, OUT['accuracy']['rf']*100, OUT['accuracy']['lr']*100]
bars = plt.bar(models_list, accs)
plt.ylabel("Accuracy (%)"); plt.xlabel("Machine Learning Models")
plt.title("Model Accuracy Comparison (post-dedup, held-out test set)")
for bar in bars:
    h = bar.get_height()
    plt.text(bar.get_x()+bar.get_width()/2, h, f'{h:.2f}%', ha='center')
plt.ylim(0,105); plt.tight_layout(); plt.savefig("fig_accuracy_comparison.png", dpi=150); plt.close()

# Isolation Forest
from sklearn.ensemble import IsolationForest
benign_idx = classes.index('BENIGN')
benign_mask_train = (y_train == benign_idx)
X_train_benign = X_train[benign_mask_train]

iso = IsolationForest(n_estimators=200, contamination='auto', random_state=RANDOM_STATE)
iso.fit(X_train_benign)
iso_pred_raw = iso.predict(X_test)
iso_pred_binary = np.where(iso_pred_raw == -1, 1, 0)
y_test_binary = np.where(y_test == benign_idx, 0, 1)

OUT['iso_forest_report'] = classification_report(y_test_binary, iso_pred_binary, target_names=['Normal','Anomalous'], output_dict=True)

cm_iso = confusion_matrix(y_test_binary, iso_pred_binary)
plt.figure(figsize=(5,4))
sns.heatmap(cm_iso, annot=True, fmt='d', cmap='Oranges', xticklabels=['Normal','Anomalous'], yticklabels=['Normal','Anomalous'])
plt.title("Isolation Forest — Binary Anomaly Detection"); plt.xlabel("Predicted"); plt.ylabel("Actual")
plt.tight_layout(); plt.savefig("fig_iso_confusion_matrix.png", dpi=150); plt.close()

rf_pred_binary = np.where(rf_pred == benign_idx, 0, 1)
OUT['rf_binary_report'] = classification_report(y_test_binary, rf_pred_binary, target_names=['Normal','Anomalous'], output_dict=True)

with open("results_stage2.json", "w") as f:
    json.dump(OUT, f, indent=2, default=str)

print("STAGE2 DONE in", time.time()-t0, "s")
print("Accuracy:", OUT['accuracy'])
print("F1 macro:", OUT['f1_macro'])
