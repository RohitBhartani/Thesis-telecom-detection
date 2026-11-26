import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

# ---------------------------------------------------------------
md("""# Real-Time Cybersecurity Threat Detection in Telecommunications Using Machine Learning

**Research Questions**
1. How can network traffic features be used to distinguish between normal and malicious activities?
2. Which machine learning algorithms provide the best performance for cyber attack detection?
3. How effectively can anomalies be detected in real-time or near real-time environments?
4. What challenges arise when applying machine learning to telecom network security?

**Methodology mapping**

| Step | Methodology item | Where it happens in this notebook |
|---|---|---|
| 1 | Data collection | Section 1 |
| 2 | Preprocessing + feature selection | Sections 2, 5, 6 |
| 3 | Model development (RF, SVM, DT) | Section 8 |
| 4 | Anomaly detection: classification + clustering | Sections 8 (classification) and 10 (unsupervised anomaly detection) |
| 5 | Evaluation: accuracy, precision, recall, F1 | Section 9 |
| 6 | Implementation: Python, Pandas, Scikit-learn, Matplotlib | Throughout |

**Scope note (Limitations, expanded in Section 12).** The dataset used (CICIDS2017) is a
general enterprise-LAN capture, not a telecom-core capture (no SS7/GTP/Diameter/RAN
traffic). It is used here as a proxy for IP-layer network traffic, since telecom
networks increasingly carry IP traffic (e.g. backhaul, IMS, OSS/BSS interfaces) with
comparable flow-level statistics. This substitution is stated explicitly, not implied,
so the thesis does not overreach on the "telecommunications" framing in RQ4.
""")

# ---------------------------------------------------------------
md("## 1. Data Collection")
code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

pd.set_option('display.max_columns', 100)""")

code("""# CICIDS2017 daily captures. "Thesis_data.csv.csv" is the Friday-Afternoon-DDoS capture,
# renamed for this project; "portscan" is the Friday-Afternoon-PortScan capture.
monday = pd.read_csv("Monday-WorkingHours.csv.csv")
tuesday = pd.read_csv("Tuesday-WorkingHours.csv.csv")
wednesday = pd.read_csv("Wednesday-workingHours.csv.csv")
portscan = pd.read_csv("Friday-WorkingHours-Afternoon-PortScan.csv.csv")
friday = pd.read_csv("Thesis_data.csv.csv")  # Friday-Afternoon-DDoS""")

code("""# CICIDS2017 CSVs ship with leading whitespace in column names — strip it once, everywhere.
for df in (monday, tuesday, wednesday, friday, portscan):
    df.columns = df.columns.str.strip()""")

code("""print("Monday");    print(monday["Label"].value_counts())
print("\\nTuesday");   print(tuesday["Label"].value_counts())
print("\\nWednesday"); print(wednesday["Label"].value_counts())
print("\\nFriday (DDoS)"); print(friday["Label"].value_counts())
print("\\nFriday Afternoon PortScan"); print(portscan["Label"].value_counts())""")

# ---------------------------------------------------------------
md("""## 2. Class Extraction and Balancing

RQ1 requires features that separate normal from malicious traffic across *multiple*
attack types, not just one. The raw captures are heavily imbalanced (BENIGN alone is
~530k rows on Monday vs. 11 Heartbleed rows on Wednesday), so classes are extracted
per attack type and stratified down to a common size before modeling. Heartbleed
(11 rows) is excluded — too few samples to train or evaluate reliably.""")

code("""benign_df     = monday[monday['Label'] == 'BENIGN']
ddos_df       = friday[friday['Label'] == 'DDoS']
portscan_df   = portscan[portscan['Label'] == 'PortScan']
hulk_df       = wednesday[wednesday['Label'] == 'DoS Hulk']
goldeneye_df  = wednesday[wednesday['Label'] == 'DoS GoldenEye']
slowloris_df  = wednesday[wednesday['Label'] == 'DoS slowloris']
slowhttp_df   = wednesday[wednesday['Label'] == 'DoS Slowhttptest']
ftp_df        = tuesday[tuesday['Label'] == 'FTP-Patator']
ssh_df        = tuesday[tuesday['Label'] == 'SSH-Patator']

class_frames = {
    'BENIGN': benign_df, 'DDoS': ddos_df, 'PortScan': portscan_df,
    'DoS Hulk': hulk_df, 'DoS GoldenEye': goldeneye_df,
    'DoS Slowloris': slowloris_df, 'DoS Slowhttptest': slowhttp_df,
    'FTP-Patator': ftp_df, 'SSH-Patator': ssh_df,
}
for name, frame in class_frames.items():
    print(f"{name:<20}{len(frame)}")""")

code("""plt.figure(figsize=(12, 6))
plt.bar(class_frames.keys(), [len(v) for v in class_frames.values()])
plt.title("Class Distribution Before Balancing")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Records")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()""")

code("""# Every class has at least 5,000 rows, so 5,000-per-class stratified undersampling
# balances the dataset without needing synthetic oversampling (e.g. SMOTE).
SAMPLE_SIZE = 5000
RANDOM_STATE = 42

sampled = {name: frame.sample(n=SAMPLE_SIZE, random_state=RANDOM_STATE)
           for name, frame in class_frames.items()}

final_df = pd.concat(sampled.values(), ignore_index=True)
final_df = final_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

print(final_df.shape)
print(final_df['Label'].value_counts())""")

code("""balanced_counts = final_df['Label'].value_counts()
plt.figure(figsize=(10, 5))
balanced_counts.plot(kind='bar')
plt.title("Class Distribution After Balancing")
plt.xlabel("Traffic Class")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------
md("## 3. Data Quality Checks")
code("""final_df.info()""")
code("""final_df.describe()""")
code("""final_df.isnull().sum().sum()""")

code("""n_inf = np.isinf(final_df.select_dtypes(include=[np.number])).sum().sum()
print("Infinite values:", n_inf)

# Flow Bytes/s and Flow Packets/s can be inf when Flow Duration is 0 — a known
# CICIDS2017 artifact. Convert to NaN and drop those rows.
final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
final_df.dropna(inplace=True)
print(final_df.shape)""")

# ---------------------------------------------------------------
md("""## 4. Duplicate Removal (fixed — must happen *before* the train/test split)

The original pipeline detected duplicate rows but split the data into train/test
before removing them. If a duplicated flow record lands in both the training and
test sets, the model can "memorize" it and the reported accuracy is inflated —
a data leakage bug, not a genuine measure of generalization. Duplicates are removed
here, before splitting.""")

code("""print("Duplicate rows found:", final_df.duplicated().sum())
final_df = final_df.drop_duplicates().reset_index(drop=True)
print("Shape after dedup:", final_df.shape)
print(final_df['Label'].value_counts())""")

# ---------------------------------------------------------------
md("## 5. Label Encoding")
code("""from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
final_df['Label'] = le.fit_transform(final_df['Label'])

for i, label in enumerate(le.classes_):
    print(i, label)""")

# ---------------------------------------------------------------
md("""## 6. Feature Selection

RQ1 asks which traffic features distinguish normal from malicious activity. Rather
than using all 78 raw flow features blindly, importance is assessed after model
training (Section 8.4) and interpreted in Section 12 alongside a known caveat about
`Destination Port` in this dataset.""")

code("""X = final_df.drop('Label', axis=1)
y = final_df['Label']""")

# ---------------------------------------------------------------
md("## 7. Train/Test Split and Scaling")
code("""from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=RANDOM_STATE,
    stratify=y
)
print("Train:", X_train.shape, " Test:", X_test.shape)""")

code("""from sklearn.preprocessing import StandardScaler

# Tree-based models (Decision Tree, Random Forest) are scale-invariant and are
# trained on the raw features. Logistic Regression and SVM are distance/gradient
# based and require scaled input, so a separate scaled copy is kept for them.
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)""")

# ---------------------------------------------------------------
md("""## 8. Model Development

Per the methodology, three supervised classifiers are trained: **Random Forest**,
**Support Vector Machine (SVM)**, and **Decision Tree**. Logistic Regression is kept
as an additional, cheaper linear baseline for comparison — clearly labeled as
supplementary, not one of the three named methodology models.""")

md("### 8.1 Decision Tree")
code("""from sklearn.tree import DecisionTreeClassifier

start = time.time()
dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
dt.fit(X_train, y_train)
dt_train_time = time.time() - start
print(f"Decision Tree training time: {dt_train_time:.3f}s")""")

md("### 8.2 Random Forest")
code("""from sklearn.ensemble import RandomForestClassifier

start = time.time()
rf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
rf.fit(X_train, y_train)
rf_train_time = time.time() - start
print(f"Random Forest training time: {rf_train_time:.3f}s")""")

md("""### 8.3 Support Vector Machine

SVM (RBF kernel) scales poorly with dataset size (roughly O(n^2)-O(n^3)). On modest
hardware, training on the full ~36k-row training set can take a long time. If
training is too slow, either switch to `kernel='linear'` / `LinearSVC`, or train on
a stratified subsample — but state whichever choice is made explicitly in the
thesis text, since it affects reported accuracy.""")
code("""from sklearn.svm import SVC

start = time.time()
svm = SVC(kernel='rbf', random_state=RANDOM_STATE)
svm.fit(X_train_scaled, y_train)
svm_train_time = time.time() - start
print(f"SVM training time: {svm_train_time:.3f}s")""")

md("### 8.4 Logistic Regression (supplementary baseline)")
code("""from sklearn.linear_model import LogisticRegression

start = time.time()
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train_scaled, y_train)
lr_train_time = time.time() - start
print(f"Logistic Regression training time: {lr_train_time:.3f}s")""")

md("### 8.5 Feature Importance (Random Forest)")
code("""importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf.feature_importances_
}).sort_values(by='Importance', ascending=False)

print(importance.head(10))""")

code("""top10 = importance.head(10)
plt.figure(figsize=(10, 6))
plt.barh(top10['Feature'], top10['Importance'])
plt.title("Top 10 Important Features (Random Forest)")
plt.xlabel("Importance Score")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------
md("""## 9. Evaluation (RQ2)

Predictions are computed once per model, then reused for both the classification
report and the accuracy/latency comparisons below (the original notebook printed
`classification_report` before the predictions it depended on existed — fixed here
by computing predictions first).""")

code("""dt_pred  = dt.predict(X_test)
rf_pred  = rf.predict(X_test)
svm_pred = svm.predict(X_test_scaled)
lr_pred  = lr.predict(X_test_scaled)""")

code("""from sklearn.metrics import classification_report

print("Decision Tree\\n", classification_report(y_test, dt_pred, target_names=le.classes_))
print("\\nRandom Forest\\n", classification_report(y_test, rf_pred, target_names=le.classes_))
print("\\nSVM\\n", classification_report(y_test, svm_pred, target_names=le.classes_))
print("\\nLogistic Regression\\n", classification_report(y_test, lr_pred, target_names=le.classes_))""")

code("""from sklearn.metrics import accuracy_score, f1_score

results = pd.DataFrame({
    'Model': ['Decision Tree', 'Random Forest', 'SVM', 'Logistic Regression'],
    'Accuracy': [
        accuracy_score(y_test, dt_pred),
        accuracy_score(y_test, rf_pred),
        accuracy_score(y_test, svm_pred),
        accuracy_score(y_test, lr_pred),
    ],
    'F1 (macro)': [
        f1_score(y_test, dt_pred, average='macro'),
        f1_score(y_test, rf_pred, average='macro'),
        f1_score(y_test, svm_pred, average='macro'),
        f1_score(y_test, lr_pred, average='macro'),
    ],
    'Train Time (s)': [dt_train_time, rf_train_time, svm_train_time, lr_train_time],
})
results""")

code("""plt.figure(figsize=(8, 5))
bars = plt.bar(results['Model'], results['Accuracy'] * 100)
plt.ylabel("Accuracy (%)")
plt.xlabel("Machine Learning Models")
plt.title("Model Accuracy Comparison (post-dedup, held-out test set)")
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width() / 2, height, f'{height:.2f}%', ha='center')
plt.ylim(0, 105)
plt.tight_layout()
plt.show()""")

code("""from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()""")

# ---------------------------------------------------------------
md("""## 10. Real-Time / Near-Real-Time Detection Latency (RQ3)

RQ3 asks how effectively anomalies can be detected in real time. Accuracy alone
does not answer this — a model also needs to classify a flow fast enough to be
useful inline. This section measures per-flow inference latency for each trained
model, which is the direct evidence for RQ3, not just training time.""")

code("""def measure_inference_latency(model, X_input, n_repeats=5):
    \"\"\"Average per-sample prediction latency in milliseconds, timed over the
    full test set and averaged across repeats to reduce noise.\"\"\"
    times = []
    for _ in range(n_repeats):
        start = time.perf_counter()
        model.predict(X_input)
        times.append(time.perf_counter() - start)
    avg_batch_time = np.mean(times)
    per_sample_ms = (avg_batch_time / len(X_input)) * 1000
    return avg_batch_time, per_sample_ms

latency_rows = []
for name, model, X_in in [
    ("Decision Tree", dt, X_test),
    ("Random Forest", rf, X_test),
    ("SVM", svm, X_test_scaled),
    ("Logistic Regression", lr, X_test_scaled),
]:
    batch_s, per_sample_ms = measure_inference_latency(model, X_in)
    latency_rows.append({
        "Model": name,
        "Batch Predict Time (s) for {} flows".format(len(X_test)): batch_s,
        "Per-Flow Latency (ms)": per_sample_ms,
        "Flows/sec (throughput)": len(X_test) / batch_s,
    })

latency_df = pd.DataFrame(latency_rows)
latency_df""")

md("""Interpretation for the thesis: a per-flow latency in the low single-digit
milliseconds (typical for Decision Tree / Random Forest) is compatible with
near-real-time, inline classification of network flows. SVM with an RBF kernel is
usually the slowest at inference time as well as training time, which is a
practical argument against it for real-time deployment even if its accuracy is
competitive — this trade-off directly answers RQ2 and RQ3 together, and should be
stated explicitly rather than just reporting accuracy.""")

# ---------------------------------------------------------------
md("""## 11. Unsupervised Anomaly Detection (methodology step 4: clustering)

The methodology specifies applying **both** classification and clustering
techniques for anomaly detection; the original notebook only implemented
classification. Isolation Forest is added here as an unsupervised method: it is
trained **only on BENIGN traffic**, so it never sees attack labels, and instead
learns what "normal" looks like and flags anything that deviates. This is the
closer analogue to a real deployment, where genuinely novel/zero-day attacks have
no labeled training examples — directly relevant to RQ1 and RQ4.""")

code("""from sklearn.ensemble import IsolationForest

# Train only on benign flows from the training split.
benign_mask_train = (y_train == le.transform(['BENIGN'])[0])
X_train_benign = X_train[benign_mask_train]

iso_forest = IsolationForest(
    n_estimators=200,
    contamination='auto',
    random_state=RANDOM_STATE,
)
iso_forest.fit(X_train_benign)

# IsolationForest predicts 1 = normal, -1 = anomaly. Convert to a binary
# "is this flow malicious?" label for comparison against the true labels.
iso_pred_raw = iso_forest.predict(X_test)
iso_pred_binary = np.where(iso_pred_raw == -1, 1, 0)  # 1 = flagged anomalous

y_test_binary = np.where(y_test == le.transform(['BENIGN'])[0], 0, 1)  # 1 = actually malicious""")

code("""from sklearn.metrics import classification_report as creport

print("Isolation Forest (unsupervised, benign-only training) — binary anomaly detection")
print(creport(y_test_binary, iso_pred_binary, target_names=['Normal', 'Anomalous']))""")

code("""cm_iso = confusion_matrix(y_test_binary, iso_pred_binary)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_iso, annot=True, fmt='d', cmap='Oranges',
            xticklabels=['Normal', 'Anomalous'], yticklabels=['Normal', 'Anomalous'])
plt.title("Isolation Forest — Binary Anomaly Detection")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()""")

md("""Compare this against a binary collapse of the supervised Random Forest
(benign vs. any-attack) to make an apples-to-apples statement in the thesis about
supervised vs. unsupervised detection effectiveness — supervised classification
should outperform on known attack types (since it was trained on them), while the
unsupervised approach is the more meaningful test of generalization to attack
types not present in training, which is the practical anomaly-detection scenario
RQ1 and RQ3 are really asking about.""")
code("""rf_pred_binary = np.where(rf_pred == le.transform(['BENIGN'])[0], 0, 1)
print("Random Forest, collapsed to binary (benign vs. attack)")
print(creport(y_test_binary, rf_pred_binary, target_names=['Normal', 'Anomalous']))""")

# ---------------------------------------------------------------
md("""## 12. Limitations and Challenges (RQ4)

This section should be written up in the thesis discussion, not left implicit in
the code. Key points supported directly by this notebook's results:

**Dataset scope vs. "telecommunications" framing.** CICIDS2017 is an enterprise
LAN capture (workstations, servers, standard TCP/IP flows) — it does not contain
telecom-core protocols (SS7, GTP, Diameter, RAN signalling). It is used here as a
proxy for general IP-layer network traffic, on the basis that telecom operators
also carry substantial IP traffic (backhaul, IMS, OSS/BSS, subscriber-facing web
and API traffic) with similar flow-level statistical structure. State this
substitution explicitly in the thesis rather than implying the dataset is
telecom-native; where possible, note it as future work to validate findings on an
operator-specific or 5G/SDN-specific capture.

**`Destination Port` dominates feature importance (Section 8.5).** This is a
documented pitfall with CICIDS2017 specifically: many attack flows in the capture
target a small number of fixed ports, so the model partly learns "which port was
this," which will not generalize to attacks against arbitrary or randomized ports
in a live network. Report this as a caveat on the feature importance result, not
as a validated real-world signal.

**Near-)real-time evaluation is simulated, not live.** Section 10 measures batch
inference latency on already-computed flow features; it does not include flow
capture and feature extraction latency (e.g. via CICFlowMeter or an NFV probe) that
a genuine real-time pipeline would incur. State this explicitly as a simplification.

**Single train/test split.** Results use one stratified 80/20 split rather than
k-fold cross-validation. This is faster but gives a single point estimate rather
than a distribution of performance; consider adding 5-fold cross-validation as a
robustness check if time permits.

**Duplicate flows in CICIDS2017.** Confirmed in Section 4 (thousands of duplicate
rows before dedup) — a known characteristic of this dataset from how flows were
exported. Removing them before splitting (done here) avoids inflated accuracy, but
should still be reported as a data-quality issue encountered, since it directly
answers "what challenges arise when applying ML to \\[this kind of] network
security data" (RQ4).
""")

nb['cells'] = cells

with open('/sessions/clever-jolly-knuth/mnt/outputs/thesis_corrected.ipynb', 'w') as f:
    nbf.write(nb, f)

print("done, cells:", len(cells))
