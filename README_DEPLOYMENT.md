# 🚀 Guide de Déploiement - Modèle XGBoost avec Flask

## 📋 Prérequis

Assurez-vous d'avoir Python 3.7+ installé sur votre système.

## 🔧 Installation

### 1. Installer les dépendances

```powershell
pip install -r requirements.txt
```

## 📊 Entraînement du Modèle

### 2. Entraîner et sauvegarder le modèle

Avant de lancer l'application Flask, vous devez entraîner le modèle une seule fois :

```powershell
python train_model.py
```

Ce script va :
- ✅ Charger les données depuis `prediction.csv`
- ✅ Nettoyer et préparer les données
- ✅ Entraîner le modèle XGBoost avec optimisation des hyperparamètres
- ✅ Sauvegarder le modèle dans `xgboost_model.pkl`
- ✅ Afficher les performances (Accuracy, AUC)

**Note:** Ce script peut prendre quelques minutes selon votre machine.

## 🌐 Lancement de l'Application

### 3. Démarrer le serveur Flask

```powershell
python app.py
```

L'application sera accessible sur : **http://127.0.0.1:5001**

## 📁 Structure des Fichiers

```
flaskapp/
│
├── app.py                      # Application Flask principale (modifiée)
├── train_model.py              # Script d'entraînement (nouveau)
├── xgboost_model.pkl           # Modèle sauvegardé (généré)
├── prediction.csv              # Données d'entraînement
├── predictions.db              # Base de données SQLite
├── requirements.txt            # Dépendances (mise à jour)
│
└── templates/                  # Templates HTML
    ├── home.html
    ├── models2.html
    ├── result.html
    └── ...
```

## 🎯 Fonctionnement

### Prédiction Locale avec le Modèle .pkl

L'application Flask charge maintenant le modèle XGBoost directement depuis le fichier `.pkl` au démarrage :

1. **Chargement automatique** : Le modèle est chargé au démarrage de l'application
2. **Prédiction locale** : Les prédictions sont faites directement dans Flask (pas besoin d'API externe)
3. **Performances** : Réponses instantanées
4. **Historique** : Toutes les prédictions sont sauvegardées dans la base de données SQLite

### Endpoint de Prédiction

- **URL** : `/models2/predict`
- **Méthode** : POST
- **Format** : Form data (depuis le formulaire HTML)

### Données Requises

Le formulaire doit contenir les champs suivants :
- HighBP, HighChol, CholCheck
- BMI (indice de masse corporelle)
- Smoker, Stroke, HeartDiseaseorAttack
- PhysActivity, Fruits, Veggies
- HvyAlcoholConsump, AnyHealthcare, NoDocbcCost
- GenHlth, MentHlth, PhysHlth
- DiffWalk, Sex, Age, Education, Income

### Résultat de la Prédiction

Le modèle retourne :
- **prediction_value** : 0 (pas de risque) ou 1 (risque détecté)
- **probability** : Probabilité en pourcentage
- **diabetes_status** : "Risque de maladie cardiaque" ou "Pas de risque détecté"
- **risk_level** : "Élevé" ou "Faible"

## 🔍 Dépannage

### Erreur : "Modèle non chargé"

Si vous voyez ce message, cela signifie que le fichier `xgboost_model.pkl` n'existe pas ou est corrompu.

**Solution** :
```powershell
python train_model.py
```

### Erreur : "Module not found"

Si vous rencontrez une erreur d'import, réinstallez les dépendances :

```powershell
pip install -r requirements.txt --upgrade
```

### Le modèle ne prédit pas correctement

Vérifiez que :
1. Le fichier `prediction.csv` contient bien les données
2. Les colonnes correspondent à celles attendues par le modèle
3. Le script `train_model.py` s'est exécuté sans erreur

## 📈 Améliorations Futures

- Ajouter une page pour ré-entraîner le modèle depuis l'interface
- Implémenter un système de versioning des modèles
- Ajouter des visualisations des prédictions en temps réel
- Créer une API REST pour les prédictions

## 💡 Avantages de cette Architecture

✅ **Simple** : Un seul fichier `app.py` pour tout gérer
✅ **Rapide** : Prédictions locales instantanées
✅ **Portable** : Le fichier `.pkl` contient tout ce dont vous avez besoin
✅ **Reproductible** : Le script `train_model.py` peut être exécuté à tout moment
✅ **Traçable** : Historique complet dans SQLite

## 📞 Support

En cas de problème, vérifiez :
1. Les logs dans le terminal
2. Le fichier `predictions.db` (doit exister)
3. Le fichier `xgboost_model.pkl` (doit exister après train_model.py)
