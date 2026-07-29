import pandas as pd 
import numpy as np
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import ( LabelEncoder,StandardScaler)
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

# loading feature matrix 

df = pd.read_csv("/home/ibab/ChromosomeX_Project/data/feature_matrix.csv")
print("Feature Matrix Loaded") 
print(f"Dataset shape: {df.shape}")

constant_features = ["Average_DP","Filtered_count", "PASS_percentage", "Known_variants", "rsID_variants"]
redundant_features = ["PASS_count", "Novel_variants", "SNV_count", "MODERATE", "MODIFIER","MODERATE_Impact_Percentage"]

selected_features = ["LoF_Variant_Percentage","MODERATE_Impact_Percentage","LOW_Impact_Percentage","MODIFIER_Impact_Percentage","Nonsense_Pct","Regulatory_NonCoding_Pct","Intronic_Pct","Intergenic_Pct","TiTv_ratio","Heterozygosity_Ratio","InsDel_Ratio"]

X = df[selected_features]
y = df["Label"]

print(f"Number of samples: {X.shape[0]}")
print(f"Number of features: {X.shape[1]}")

encoder = LabelEncoder()
y = encoder.fit_transform(y)

print("\nClasses: ")
print(encoder.classes_)

cv = StratifiedKFold(n_splits=5 ,shuffle=True,  random_state=88)

model = { "Logistic Regression": LogisticRegression(max_iter=155, random_state=88),
           "Random Forest": RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=88),
           "XGBoost": XGBClassifier(objective="multi:softprob", num_class=3, n_estimators= 300, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8, random_state=88, eval_metric="mlogloss")}

results = []

print("\n")
print("Model comparison")

for model_name, model in model.items():
    print(model_name)
    print("\n")
    accuracy_scores = []
    precision_scores = []
    recall_scores =[]
    f1_scores = []

    fold = 1
    for train_index, test_index in cv.split(X,y):
        print(f"\nFold {fold}")

        X_train = X.iloc[train_index]
        y_train = y[train_index]

        X_test = X.iloc[test_index]
        y_test = y[test_index]
        

        if model_name == "Logistic Regression":

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            model.fit (X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)

        else: 
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)



        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred,average="weighted", zero_division=0)
        recall = recall_score(y_test,y_pred,average="weighted",zero_division=0)
        f1 = f1_score(y_test,y_pred,average="weighted",zero_division=0)

        accuracy_scores.append(accuracy)
        precision_scores.append(precision)
        recall_scores.append(recall)
        f1_scores.append(f1)

        print(f"Accuracy : {accuracy:.2f}")
        print(f"Precision: {precision:.2f}")
        print(f"Recall   : {recall:.2f}")
        print(f"F1 Score : {f1:.2f}")

        fold += 1

    

    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)

    print("\nFinal Performance")

    print(f"F1 Score : {mean_f1:.2f} ± {std_f1:.2f}")

    results.append({

        "Model": model_name, 

        "Mean F1 Score": mean_f1,
        "Std F1 Score": std_f1

    })


results_df = pd.DataFrame(results)

print("\n")
print("FINAL MODEL COMPARISON")

print(results_df)