import pandas as pd
import numpy as np
import json, time

RANDOM_STATE = 42
OUT = {}
t0 = time.time()

final_df = pd.read_csv("Final_Thesis_Dataset.csv")
OUT['initial_shape'] = list(final_df.shape)

OUT['null_total'] = int(final_df.isnull().sum().sum())
n_inf = int(np.isinf(final_df.select_dtypes(include=[np.number])).sum().sum())
OUT['inf_total'] = n_inf
final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
final_df.dropna(inplace=True)
OUT['shape_after_inf_dropna'] = list(final_df.shape)

dup_count = int(final_df.duplicated().sum())
OUT['duplicates_found'] = dup_count
final_df = final_df.drop_duplicates().reset_index(drop=True)
OUT['shape_after_dedup'] = list(final_df.shape)
OUT['class_counts_after_dedup'] = {str(k): int(v) for k, v in final_df['Label'].value_counts().items()}

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
final_df['Label'] = le.fit_transform(final_df['Label'])
OUT['label_mapping'] = {int(i): label for i, label in enumerate(le.classes_)}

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

np.save("X_train.npy", X_train.values)
np.save("X_test.npy", X_test.values)
np.save("X_train_scaled.npy", X_train_scaled)
np.save("X_test_scaled.npy", X_test_scaled)
np.save("y_train.npy", y_train.values)
np.save("y_test.npy", y_test.values)
with open("feature_names.json", "w") as f:
    json.dump(list(X.columns), f)
with open("classes.json", "w") as f:
    json.dump(list(le.classes_), f)

with open("results_stage1.json", "w") as f:
    json.dump(OUT, f, indent=2, default=str)

print("STAGE1 DONE in", time.time() - t0, "s")
print(json.dumps(OUT, indent=2, default=str))
