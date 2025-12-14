"""
Script pour entraîner le modèle XGBoost et le sauvegarder en format .pkl
Exécutez ce script une seule fois pour créer le fichier xgboost_model.pkl
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import pickle

print("🚀 Démarrage de l'entraînement du modèle...")

# 1️⃣ CHARGEMENT DES DONNÉES
# ============================================================
df = pd.read_csv("prediction.csv", sep=None, engine='python')
print(f"✅ Données chargées : {df.shape[0]} lignes, {df.shape[1]} colonnes")

# 2️⃣ NETTOYAGE DES DONNÉES (simplifié)
# ============================================================
df_clean = df.copy()

# Gestion des valeurs manquantes
if 'BMI' in df_clean.columns:
    df_clean['BMI'] = df_clean['BMI'].fillna(df_clean['BMI'].median())

# Filtrer pour les personnes diabétiques
if 'Diabetes' in df_clean.columns:
    df_diabetic = df_clean[df_clean['Diabetes'] == 'Yes'].copy()
    print(f"✅ Dataset filtré : {df_diabetic.shape[0]} personnes diabétiques")
else:
    print("⚠️ Colonne 'Diabetes' non trouvée, utilisation du dataset complet")
    df_diabetic = df_clean.copy()

# 3️⃣ ENCODAGE DES VARIABLES CATÉGORIELLES
# ============================================================
df_encoded = df_diabetic.copy()
le = LabelEncoder()

categorical_columns = df_encoded.select_dtypes(include=['object']).columns
for col in categorical_columns:
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

print(f"✅ Variables encodées : {len(categorical_columns)} colonnes")

# 4️⃣ SÉPARATION FEATURES/TARGET
# ============================================================
if 'Heart_Disease' not in df_encoded.columns:
    print("❌ Erreur : colonne 'Heart_Disease' non trouvée")
    exit(1)

X = df_encoded.drop(columns=['Heart_Disease'])
y = df_encoded['Heart_Disease']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"✅ Données divisées : Train={len(X_train)}, Test={len(X_test)}")

# 5️⃣ CALCUL DU POIDS DES CLASSES
# ============================================================
scale_weight = (len(y_train) - y_train.sum()) / y_train.sum()
print(f"✅ Scale weight calculé : {scale_weight:.2f}")

# 6️⃣ DÉFINITION DU MODÈLE XGBOOST
# ============================================================
model = xgb.XGBClassifier(
    objective='binary:logistic',
    learning_rate=0.1,
    n_estimators=200,
    max_depth=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.5,
    reg_lambda=1.0,
    gamma=0.2,
    scale_pos_weight=scale_weight,
    max_delta_step=1,
    seed=42,
    use_label_encoder=False,
    eval_metric='auc'
)

# 7️⃣ HYPERPARAMÈTRES POUR OPTIMISATION (OPTIONNEL - RAPIDE)
# ============================================================
print("🔄 Recherche des meilleurs hyperparamètres (version rapide)...")

param_dist = {
    'n_estimators': [150, 200, 250],
    'max_depth': [4, 5, 6],
    'learning_rate': [0.05, 0.1],
    'subsample': [0.8, 0.9],
    'colsample_bytree': [0.8, 0.9],
    'gamma': [0.1, 0.2],
    'reg_alpha': [0.5, 1.0],
    'reg_lambda': [1.0, 2.0]
}

random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_dist,
    n_iter=20,  # Réduit pour accélérer
    scoring='roc_auc',
    cv=3,  # Réduit pour accélérer
    verbose=1,
    random_state=42,
    n_jobs=-1
)

# 8️⃣ ENTRAÎNEMENT
# ============================================================
print("🔄 Entraînement du modèle en cours...")
random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_
print(f"\n✅ Meilleurs paramètres : {random_search.best_params_}")

# 9️⃣ ÉVALUATION
# ============================================================
from sklearn.metrics import accuracy_score, roc_auc_score

y_pred = best_model.predict(X_test)
y_prob = best_model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_prob)

print(f"\n📊 Performance du modèle :")
print(f"→ Accuracy : {accuracy:.3f}")
print(f"→ AUC Score : {auc:.3f}")

# 🔟 SAUVEGARDE DU MODÈLE EN .PKL
# ============================================================
model_data = {
    'model': best_model,
    'feature_names': X.columns.tolist(),
    'best_params': random_search.best_params_,
    'accuracy': accuracy,
    'auc': auc
}

with open('xgboost_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\n✅ Modèle sauvegardé avec succès dans 'xgboost_model.pkl'")
print(f"📦 Contenu : modèle + {len(X.columns)} features + métriques")
print("\n🎉 Entraînement terminé ! Vous pouvez maintenant utiliser le modèle avec Flask.")
