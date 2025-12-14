from flask import Flask, render_template, request, redirect, url_for, jsonify
from datetime import datetime
import requests
import json
import sqlite3
import os
import pickle
import numpy as np
import pandas as pd

app = Flask(__name__)
app.secret_key = 'votre_cle_secrete_ici'

# ⚙️ CONFIGURATION
API_PREDICTION_URL = "http://localhost:5000/predict"
DATABASE_PATH = "predictions.db"
MODEL_PATH = "xgboost_model.pkl"
KPROTOTYPES_MODEL_PATH = "diabetes_model.pkl"
HEALTH_CLUSTERING_MODEL_PATH = "model.pkl"

# ============= CHARGEMENT DU MODÈLE =============

def load_model():
    """Charge le modèle XGBoost depuis le fichier .pkl"""
    try:
        with open(MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        print(f"[OK] Modele charge depuis {MODEL_PATH}")
        print(f"[INFO] Accuracy: {model_data.get('accuracy', 'N/A')}")
        print(f"[INFO] AUC: {model_data.get('auc', 'N/A')}")
        return model_data
    except FileNotFoundError:
        print(f"[WARNING] Fichier {MODEL_PATH} non trouve. Executez train_model.py d'abord.")
        return None
    except Exception as e:
        print(f"[ERROR] Erreur lors du chargement du modele: {e}")
        return None

# Charger le modèle au démarrage
MODEL_DATA = load_model()

# ============= CHARGEMENT DU MODÈLE K-PROTOTYPES =============

def load_kprototypes_model():
    """Charge le modèle K-Prototypes depuis le fichier .pkl"""
    try:
        with open(KPROTOTYPES_MODEL_PATH, 'rb') as f:
            model_data = pickle.load(f)
        
        kprototypes_model = model_data['model']
        scaler = model_data['scaler']
        features = model_data['features']
        numerical_cols = model_data['numerical_cols']
        categorical_indices = model_data['categorical_indices']
        cluster_profiles = model_data['cluster_profiles']
        
        print("\n" + "="*60)
        print("[OK] MODELE K-PROTOTYPES CHARGE AVEC SUCCES!")
        print("="*60)
        print(f"   Features: {features}")
        print(f"   Clusters: {model_data['n_clusters']}")
        print(f"   Silhouette Score: {model_data['silhouette_score']:.4f}")
        print("="*60 + "\n")
        
        return {
            'model': kprototypes_model,
            'scaler': scaler,
            'features': features,
            'numerical_cols': numerical_cols,
            'categorical_indices': categorical_indices,
            'cluster_profiles': cluster_profiles,
            'n_clusters': model_data['n_clusters'],
            'silhouette_score': model_data['silhouette_score']
        }
    except FileNotFoundError:
        print(f"\n[WARNING] Fichier {KPROTOTYPES_MODEL_PATH} non trouve.")
        print("[INFO] Placez diabetes_model.pkl dans le meme dossier\n")
        return None
    except Exception as e:
        print(f"\n[ERROR] ERREUR lors du chargement du modele K-Prototypes: {e}\n")
        return None

# Charger le modèle K-Prototypes au démarrage
KPROTOTYPES_DATA = load_kprototypes_model()

# ============= CHARGEMENT DU MODÈLE HEALTH CLUSTERING =============

def load_health_clustering_model():
    """Charge le modèle Health Clustering K-Prototypes depuis le fichier .pkl"""
    try:
        with open(HEALTH_CLUSTERING_MODEL_PATH, 'rb') as f:
            pipeline = pickle.load(f)
        
        kp = pipeline["model"]
        
        # Récupérer les colonnes depuis le fichier pickle
        if "num_cols" in pipeline:
            num_cols = list(pipeline["num_cols"]) if hasattr(pipeline["num_cols"], '__iter__') and not isinstance(pipeline["num_cols"], str) else pipeline["num_cols"]
        else:
            # Fallback si les colonnes ne sont pas dans le fichier
            num_cols = ["AGE", "ANNUALCONTRIBUTION", "ANNUALCLAIMAMOUNT", "UNITSTOTAL"]
        
        # Récupérer les colonnes catégorielles (bool_cols ou cat_cols)
        if "bool_cols" in pipeline:
            cat_cols = list(pipeline["bool_cols"]) if hasattr(pipeline["bool_cols"], '__iter__') and not isinstance(pipeline["bool_cols"], str) else pipeline["bool_cols"]
        elif "cat_cols" in pipeline:
            cat_cols = list(pipeline["cat_cols"]) if hasattr(pipeline["cat_cols"], '__iter__') and not isinstance(pipeline["cat_cols"], str) else pipeline["cat_cols"]
        else:
            # Fallback si les colonnes ne sont pas dans le fichier
            cat_cols = ["ADHERENCE", "GENDER_M", "SCHEMETYPE_MEDIUM", "SCHEMETYPE_PREMIUM",
                        "DIAGNOSIS_HYPERTENSION", "COVERTYPE_STANDARD",
                        "COMORBIDITY_NO_COMORBIDITY", "COMPLICATIONDEVELOPMENT_NO_COMPLICATION"]
        
        # S'assurer que ADHERENCE est inclus si présent dans all_cols mais pas dans cat_cols
        if "columns" in pipeline:
            all_cols_list = list(pipeline["columns"])
            # Ajouter ADHERENCE aux cat_cols si elle est dans all_cols mais pas dans cat_cols
            for col in all_cols_list:
                if col not in num_cols and col not in cat_cols:
                    cat_cols.append(col)
        
        # Utiliser cat_idx du fichier ou le calculer
        if "cat_idx" in pipeline:
            cat_idx = pipeline["cat_idx"]
        else:
            all_cols = num_cols + cat_cols
            cat_idx = [i for i in range(len(num_cols), len(all_cols))]
        
        # Construire all_cols
        if "columns" in pipeline:
            all_cols = list(pipeline["columns"])  # Convertir Index pandas en liste
        else:
            all_cols = num_cols + cat_cols
        
        # Mapping des clusters
        cluster_labels = {
            0: "Seniors stables et peu coûteux",
            1: "Seniors à coûts élevés",
            2: "Adults actifs équilibrés",
            3: "Adults très coûteux"
        }
        
        print("\n" + "="*60)
        print("[OK] MODELE HEALTH CLUSTERING CHARGE AVEC SUCCES!")
        print("="*60)
        print(f"   Colonnes numeriques: {num_cols}")
        print(f"   Colonnes categorielles: {cat_cols}")
        print(f"   Toutes les colonnes: {all_cols}")
        print(f"   Indices categoriels: {cat_idx}")
        print(f"   Clusters: {len(cluster_labels)}")
        print("="*60 + "\n")
        
        return {
            'model': kp,
            'num_cols': num_cols,
            'cat_cols': cat_cols,
            'all_cols': all_cols,
            'cat_idx': cat_idx,
            'cluster_labels': cluster_labels
        }
    except FileNotFoundError:
        print(f"\n[WARNING] Fichier {HEALTH_CLUSTERING_MODEL_PATH} non trouve.")
        print("[INFO] Placez model.pkl dans le meme dossier\n")
        return None
    except Exception as e:
        print(f"\n[ERROR] ERREUR lors du chargement du modele Health Clustering: {e}\n")
        import traceback
        traceback.print_exc()
        return None

# Charger le modèle Health Clustering au démarrage
HEALTH_CLUSTERING_DATA = load_health_clustering_model()

# ============= GESTION DE LA BASE DE DONNÉES =============

def init_database():
    """Initialise la base de données et crée la table si elle n'existe pas"""
    # Utiliser un timeout pour gérer les verrouillages
    conn = sqlite3.connect(DATABASE_PATH, timeout=10.0)
    cursor = conn.cursor()
    
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            prediction_value INTEGER NOT NULL,
            diabetes_status TEXT NOT NULL,
            risk_level TEXT NOT NULL,
            
            -- Données du patient
            age INTEGER,
            sex INTEGER,
            bmi REAL,
            education INTEGER,
            income INTEGER,
            
            -- Conditions médicales
            high_bp INTEGER,
            high_chol INTEGER,
            chol_check INTEGER,
            stroke INTEGER,
            heart_disease INTEGER,
            
            -- Style de vie
            smoker INTEGER,
            phys_activity INTEGER,
            fruits INTEGER,
            veggies INTEGER,
            alcohol INTEGER,
            
            -- Santé générale
            gen_health INTEGER,
            mental_health INTEGER,
            physical_health INTEGER,
            diff_walk INTEGER,
            any_healthcare INTEGER,
            no_doc_cost INTEGER
        )
    ''')
    
    # Créer la table SegmentationII pour le modèle K-Prototypes
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS SegmentationII (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            
            -- Données d'entrée du patient
            HighBP INTEGER NOT NULL,
            HighChol INTEGER NOT NULL,
            BMI REAL NOT NULL,
            Smoker INTEGER NOT NULL,
            HvyAlcoholConsump INTEGER NOT NULL,
            HeartDiseaseorAttack INTEGER NOT NULL,
            GenHlth INTEGER NOT NULL,
            
            -- Résultats de la segmentation
            cluster INTEGER NOT NULL,
            cluster_name TEXT NOT NULL,
            color TEXT NOT NULL,
            risk_score REAL NOT NULL,
            diabetes_risk REAL NOT NULL
        )
    ''')
    
    # Créer la table HealthClustering pour le modèle models5
    try:
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS HealthClustering (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                
                -- Colonnes numériques
                AGE REAL NOT NULL,
                ANNUALCONTRIBUTION REAL NOT NULL,
                ANNUALCLAIMAMOUNT REAL NOT NULL,
                UNITSTOTAL REAL NOT NULL,
                
                -- Colonnes catégorielles
                ADHERENCE TEXT NOT NULL,
                GENDER_M TEXT NOT NULL,
                SCHEMETYPE_MEDIUM TEXT NOT NULL,
                SCHEMETYPE_PREMIUM TEXT NOT NULL,
                DIAGNOSIS_HYPERTENSION TEXT NOT NULL,
                COVERTYPE_STANDARD TEXT NOT NULL,
                COMORBIDITY_NO_COMORBIDITY TEXT NOT NULL,
                COMPLICATIONDEVELOPMENT_NO_COMPLICATION TEXT NOT NULL,
                
                -- Résultat de la prédiction
                cluster INTEGER NOT NULL,
                cluster_name TEXT NOT NULL
            )
        ''')
    except sqlite3.OperationalError as e:
        if "locked" in str(e).lower():
            print("[WARNING] Base de données verrouillée. La table sera créée lors de la première sauvegarde.")
        else:
            print(f"[WARNING] Erreur lors de la création de la table HealthClustering: {e}")
    
    conn.commit()
    conn.close()
    print("[OK] Base de donnees initialisee")

def save_prediction(prediction_data):
    """Sauvegarde une prédiction dans la base de données"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        data = prediction_data['data']
        
        cursor.execute('''
            INSERT INTO predictions (
                prediction_value, diabetes_status, risk_level,
                age, sex, bmi, education, income,
                high_bp, high_chol, chol_check, stroke, heart_disease,
                smoker, phys_activity, fruits, veggies, alcohol,
                gen_health, mental_health, physical_health, 
                diff_walk, any_healthcare, no_doc_cost
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            prediction_data['prediction_value'],
            prediction_data['diabetes_status'],
            prediction_data['risk_level'],
            data['Age'], data['Sex'], data['BMI'], data['Education'], data['Income'],
            data['HighBP'], data['HighChol'], data['CholCheck'], data['Stroke'], 
            data['HeartDiseaseorAttack'],
            data['Smoker'], data['PhysActivity'], data['Fruits'], data['Veggies'], 
            data['HvyAlcoholConsump'],
            data['GenHlth'], data['MentHlth'], data['PhysHlth'],
            data['DiffWalk'], data['AnyHealthcare'], data['NoDocbcCost']
        ))
        
        conn.commit()
        prediction_id = cursor.lastrowid
        conn.close()
        
        print(f"[OK] Prediction sauvegardee avec l'ID: {prediction_id}")
        return prediction_id
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la sauvegarde: {e}")
        return None

def save_segmentation(segmentation_data):
    """Sauvegarde une segmentation K-Prototypes dans la table SegmentationII"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO SegmentationII (
                HighBP, HighChol, BMI, Smoker, HvyAlcoholConsump,
                HeartDiseaseorAttack, GenHlth,
                cluster, cluster_name, color, risk_score, diabetes_risk
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            segmentation_data['HighBP'],
            segmentation_data['HighChol'],
            segmentation_data['BMI'],
            segmentation_data['Smoker'],
            segmentation_data['HvyAlcoholConsump'],
            segmentation_data['HeartDiseaseorAttack'],
            segmentation_data['GenHlth'],
            segmentation_data['cluster'],
            segmentation_data['cluster_name'],
            segmentation_data['color'],
            segmentation_data['risk_score'],
            segmentation_data['diabetes_risk']
        ))
        
        conn.commit()
        segmentation_id = cursor.lastrowid
        conn.close()
        
        print(f"[OK] Segmentation sauvegardee avec l'ID: {segmentation_id}")
        return segmentation_id
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la sauvegarde de la segmentation: {e}")
        return None

def save_health_clustering(clustering_data):
    """Sauvegarde une prédiction Health Clustering dans la table HealthClustering"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        cursor.execute('''
            INSERT INTO HealthClustering (
                AGE, ANNUALCONTRIBUTION, ANNUALCLAIMAMOUNT, UNITSTOTAL,
                ADHERENCE, GENDER_M, SCHEMETYPE_MEDIUM, SCHEMETYPE_PREMIUM,
                DIAGNOSIS_HYPERTENSION, COVERTYPE_STANDARD,
                COMORBIDITY_NO_COMORBIDITY, COMPLICATIONDEVELOPMENT_NO_COMPLICATION,
                cluster, cluster_name
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            clustering_data['AGE'],
            clustering_data['ANNUALCONTRIBUTION'],
            clustering_data['ANNUALCLAIMAMOUNT'],
            clustering_data['UNITSTOTAL'],
            clustering_data['ADHERENCE'],
            clustering_data['GENDER_M'],
            clustering_data['SCHEMETYPE_MEDIUM'],
            clustering_data['SCHEMETYPE_PREMIUM'],
            clustering_data['DIAGNOSIS_HYPERTENSION'],
            clustering_data['COVERTYPE_STANDARD'],
            clustering_data['COMORBIDITY_NO_COMORBIDITY'],
            clustering_data['COMPLICATIONDEVELOPMENT_NO_COMPLICATION'],
            clustering_data['cluster'],
            clustering_data['cluster_name']
        ))
        
        conn.commit()
        clustering_id = cursor.lastrowid
        conn.close()
        
        print(f"[OK] Health Clustering sauvegarde avec l'ID: {clustering_id}")
        return clustering_id
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la sauvegarde du Health Clustering: {e}")
        import traceback
        traceback.print_exc()
        return None

def get_all_health_clustering():
    """Récupère toutes les prédictions Health Clustering de la base de données"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM HealthClustering 
            ORDER BY date DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        # Convertir les résultats en liste de dictionnaires
        clusterings = []
        for row in rows:
            clustering = {
                'id': row['id'],
                'date': row['date'],
                'AGE': row['AGE'],
                'ANNUALCONTRIBUTION': row['ANNUALCONTRIBUTION'],
                'ANNUALCLAIMAMOUNT': row['ANNUALCLAIMAMOUNT'],
                'UNITSTOTAL': row['UNITSTOTAL'],
                'ADHERENCE': row['ADHERENCE'],
                'GENDER_M': row['GENDER_M'],
                'SCHEMETYPE_MEDIUM': row['SCHEMETYPE_MEDIUM'],
                'SCHEMETYPE_PREMIUM': row['SCHEMETYPE_PREMIUM'],
                'DIAGNOSIS_HYPERTENSION': row['DIAGNOSIS_HYPERTENSION'],
                'COVERTYPE_STANDARD': row['COVERTYPE_STANDARD'],
                'COMORBIDITY_NO_COMORBIDITY': row['COMORBIDITY_NO_COMORBIDITY'],
                'COMPLICATIONDEVELOPMENT_NO_COMPLICATION': row['COMPLICATIONDEVELOPMENT_NO_COMPLICATION'],
                'cluster': row['cluster'],
                'cluster_name': row['cluster_name']
            }
            clusterings.append(clustering)
        
        return clusterings
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la recuperation des Health Clustering: {e}")
        import traceback
        traceback.print_exc()
        return []

def get_all_predictions():
    """Récupère toutes les prédictions de la base de données"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row  # Pour accéder aux colonnes par nom
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM predictions 
            ORDER BY date DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        # Convertir les résultats en liste de dictionnaires
        predictions = []
        for row in rows:
            prediction = {
                'id': row['id'],
                'date': row['date'],
                'prediction_value': row['prediction_value'],
                'diabetes_status': row['diabetes_status'],
                'risk_level': row['risk_level'],
                'status_color': 'élevé' if row['risk_level'] == 'Élevé' else 'faible',
                'data': {
                    'Age': row['age'],
                    'Sex': row['sex'],
                    'BMI': row['bmi'],
                    'Education': row['education'],
                    'Income': row['income'],
                    'HighBP': row['high_bp'],
                    'HighChol': row['high_chol'],
                    'CholCheck': row['chol_check'],
                    'Stroke': row['stroke'],
                    'HeartDiseaseorAttack': row['heart_disease'],
                    'Smoker': row['smoker'],
                    'PhysActivity': row['phys_activity'],
                    'Fruits': row['fruits'],
                    'Veggies': row['veggies'],
                    'HvyAlcoholConsump': row['alcohol'],
                    'GenHlth': row['gen_health'],
                    'MentHlth': row['mental_health'],
                    'PhysHlth': row['physical_health'],
                    'DiffWalk': row['diff_walk'],
                    'AnyHealthcare': row['any_healthcare'],
                    'NoDocbcCost': row['no_doc_cost']
                }
            }
            predictions.append(prediction)
        
        return predictions
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la recuperation: {e}")
        return []

def get_all_segmentations():
    """Récupère toutes les segmentations K-Prototypes de la base de données"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('''
            SELECT * FROM SegmentationII 
            ORDER BY date DESC
        ''')
        
        rows = cursor.fetchall()
        conn.close()
        
        # Convertir les résultats en liste de dictionnaires
        segmentations = []
        for row in rows:
            segmentation = {
                'id': row['id'],
                'date': row['date'],
                'HighBP': row['HighBP'],
                'HighChol': row['HighChol'],
                'BMI': row['BMI'],
                'Smoker': row['Smoker'],
                'HvyAlcoholConsump': row['HvyAlcoholConsump'],
                'HeartDiseaseorAttack': row['HeartDiseaseorAttack'],
                'GenHlth': row['GenHlth'],
                'cluster': row['cluster'],
                'cluster_name': row['cluster_name'],
                'color': row['color'],
                'risk_score': row['risk_score'],
                'diabetes_risk': row['diabetes_risk']
            }
            segmentations.append(segmentation)
        
        return segmentations
        
    except Exception as e:
        print(f"[ERROR] Erreur lors de la recuperation des segmentations: {e}")
        return []

def get_prediction_by_id(prediction_id):
    """Récupère une prédiction spécifique par son ID"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        cursor.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                'id': row['id'],
                'date': row['date'],
                'prediction_value': row['prediction_value'],
                'diabetes_status': row['diabetes_status'],
                'risk_level': row['risk_level'],
                'data': {
                    'Age': row['age'],
                    'Sex': row['sex'],
                    'BMI': row['bmi'],
                    # ... etc
                }
            }
        return None
        
    except Exception as e:
        print(f"[ERROR] Erreur: {e}")
        return None

def get_statistics():
    """Récupère des statistiques sur les prédictions"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        
        # Total de prédictions
        cursor.execute('SELECT COUNT(*) FROM predictions')
        total = cursor.fetchone()[0]
        
        # Nombre de diabétiques
        cursor.execute('SELECT COUNT(*) FROM predictions WHERE prediction_value = 1')
        diabetic = cursor.fetchone()[0]
        
        # Nombre de non-diabétiques
        cursor.execute('SELECT COUNT(*) FROM predictions WHERE prediction_value = 0')
        non_diabetic = cursor.fetchone()[0]
        
        conn.close()
        
        return {
            'total': total,
            'diabetic': diabetic,
            'non_diabetic': non_diabetic,
            'diabetic_percentage': round((diabetic / total * 100) if total > 0 else 0, 2)
        }
        
    except Exception as e:
        print(f"[ERROR] Erreur: {e}")
        return {'total': 0, 'diabetic': 0, 'non_diabetic': 0, 'diabetic_percentage': 0}

def get_advanced_statistics():
    """Récupère des statistiques avancées pour le dashboard"""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        
        # Statistiques par âge
        cursor.execute('''
            SELECT 
                CASE 
                    WHEN age < 30 THEN '< 30'
                    WHEN age < 40 THEN '30-39'
                    WHEN age < 50 THEN '40-49'
                    WHEN age < 60 THEN '50-59'
                    ELSE '60+'
                END as age_group,
                COUNT(*) as total,
                SUM(CASE WHEN prediction_value = 1 THEN 1 ELSE 0 END) as diabetic_count
            FROM predictions
            GROUP BY age_group
            ORDER BY age_group
        ''')
        age_stats = [dict(row) for row in cursor.fetchall()]
        
        # Statistiques par sexe
        cursor.execute('''
            SELECT 
                CASE WHEN sex = 0 THEN 'Femme' ELSE 'Homme' END as gender,
                COUNT(*) as total,
                SUM(CASE WHEN prediction_value = 1 THEN 1 ELSE 0 END) as diabetic_count
            FROM predictions
            GROUP BY sex
        ''')
        gender_stats = [dict(row) for row in cursor.fetchall()]
        
        # Statistiques par IMC
        cursor.execute('''
            SELECT 
                CASE 
                    WHEN bmi < 18.5 THEN 'Sous-poids'
                    WHEN bmi < 25 THEN 'Normal'
                    WHEN bmi < 30 THEN 'Surpoids'
                    ELSE 'Obésité'
                END as bmi_category,
                COUNT(*) as total,
                SUM(CASE WHEN prediction_value = 1 THEN 1 ELSE 0 END) as diabetic_count
            FROM predictions
            GROUP BY bmi_category
        ''')
        bmi_stats = [dict(row) for row in cursor.fetchall()]
        
        # Facteurs de risque les plus fréquents chez les diabétiques
        cursor.execute('''
            SELECT 
                COALESCE(AVG(high_bp) * 100, 0) as high_bp_pct,
                COALESCE(AVG(high_chol) * 100, 0) as high_chol_pct,
                COALESCE(AVG(smoker) * 100, 0) as smoker_pct,
                COALESCE(AVG(heart_disease) * 100, 0) as heart_disease_pct,
                COALESCE(AVG(CASE WHEN phys_activity = 0 THEN 1 ELSE 0 END) * 100, 0) as no_activity_pct,
                COALESCE(AVG(bmi), 0) as avg_bmi,
                COALESCE(AVG(age), 0) as avg_age
            FROM predictions
            WHERE prediction_value = 1
        ''')
        row = cursor.fetchone()
        risk_factors = dict(row) if row else {
            'high_bp_pct': 0,
            'high_chol_pct': 0,
            'smoker_pct': 0,
            'heart_disease_pct': 0,
            'no_activity_pct': 0,
            'avg_bmi': 0,
            'avg_age': 0
        }
        
        # Évolution dans le temps (derniers 30 jours)
        cursor.execute('''
            SELECT 
                DATE(date) as day,
                COUNT(*) as total,
                SUM(CASE WHEN prediction_value = 1 THEN 1 ELSE 0 END) as diabetic_count
            FROM predictions
            WHERE date >= datetime('now', '-30 days')
            GROUP BY DATE(date)
            ORDER BY day
        ''')
        timeline = [dict(row) for row in cursor.fetchall()]
        
        conn.close()
        
        return {
            'age_stats': age_stats,
            'gender_stats': gender_stats,
            'bmi_stats': bmi_stats,
            'risk_factors': risk_factors,
            'timeline': timeline
        }
        
    except Exception as e:
        print(f"[ERROR] Erreur statistiques avancees: {e}")
        return {
            'age_stats': [],
            'gender_stats': [],
            'bmi_stats': [],
            'risk_factors': {
                'high_bp_pct': 0,
                'high_chol_pct': 0,
                'smoker_pct': 0,
                'heart_disease_pct': 0,
                'no_activity_pct': 0,
                'avg_bmi': 0,
                'avg_age': 0
            },
            'timeline': []
        }

# ============= ROUTES FLASK =============

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/models1')
def models1():
    return render_template('models1.html')

@app.route('/models2')
def models2():
    return render_template('models2.html')

@app.route('/models2/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            # Vérifier si le modèle est chargé
            if MODEL_DATA is None:
                error_message = "❌ Modèle non chargé. Veuillez exécuter train_model.py d'abord."
                return render_template('error.html', error=error_message)
            
            # Préparer les données du formulaire
            data_json = {
                "HighBP": int(request.form.get('HighBP', 0)),
                "HighChol": int(request.form.get('HighChol', 0)),
                "CholCheck": int(request.form.get('CholCheck', 1)),
                "BMI": float(request.form.get('BMI', 0)),
                "Smoker": int(request.form.get('Smoker', 0)),
                "Stroke": int(request.form.get('Stroke', 0)),
                "HeartDiseaseorAttack": int(request.form.get('HeartDiseaseorAttack', 0)),
                "PhysActivity": int(request.form.get('PhysActivity', 0)),
                "Fruits": int(request.form.get('Fruits', 0)),
                "Veggies": int(request.form.get('Veggies', 0)),
                "HvyAlcoholConsump": int(request.form.get('HvyAlcoholConsump', 0)),
                "AnyHealthcare": int(request.form.get('AnyHealthcare', 1)),
                "NoDocbcCost": int(request.form.get('NoDocbcCost', 0)),
                "GenHlth": int(request.form.get('GenHlth', 1)),
                "MentHlth": int(request.form.get('MentHlth', 0)),
                "PhysHlth": int(request.form.get('PhysHlth', 0)),
                "DiffWalk": int(request.form.get('DiffWalk', 0)),
                "Sex": int(request.form.get('Sex', 0)),
                "Age": int(request.form.get('Age', 0)),
                "Education": int(request.form.get('Education', 1)),
                "Income": int(request.form.get('Income', 1))
            }
            
            print("[INFO] Donnees recues du formulaire:", json.dumps(data_json, indent=2))
            
            # ============= PRÉDICTION AVEC LE MODÈLE LOCAL =============
            model = MODEL_DATA['model']
            feature_names = MODEL_DATA['feature_names']
            
            # Créer un DataFrame avec les features dans le bon ordre
            import pandas as pd
            input_df = pd.DataFrame([data_json])
            
            # S'assurer que toutes les colonnes nécessaires sont présentes
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Réorganiser les colonnes dans l'ordre d'entraînement
            input_df = input_df[feature_names]
            
            # Faire la prédiction
            prediction_value = int(model.predict(input_df)[0])
            prediction_proba = float(model.predict_proba(input_df)[0][1])
            
            print(f"[OK] Prediction: {prediction_value} (probabilite: {prediction_proba:.3f})")
            
            # Interpréter le résultat
            if prediction_value == 1:
                diabetes_status = "Risque de maladie cardiaque"
                risk_level = "Élevé"
                status_color = "élevé"
            else:
                diabetes_status = "Pas de risque détecté"
                risk_level = "Faible"
                status_color = "faible"
            
            # Créer l'objet de prédiction
            prediction = {
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'prediction_value': prediction_value,
                'diabetes_status': diabetes_status,
                'risk_level': risk_level,
                'status_color': status_color,
                'probability': f"{prediction_proba*100:.1f}%",
                'data': data_json
            }
            
            # 💾 SAUVEGARDER DANS LA BASE DE DONNÉES
            prediction_id = save_prediction(prediction)
            prediction['id'] = prediction_id
            
            return render_template('result.html', prediction=prediction)
                
        except ValueError as e:
            error_message = f"❌ Erreur de validation des données: {str(e)}"
            return render_template('error.html', error=error_message)
        except Exception as e:
            error_message = f"❌ Erreur inattendue: {str(e)}\n\nAssurez-vous que train_model.py a été exécuté avec succès."
            return render_template('error.html', error=error_message)
    
    return redirect(url_for('models2'))

@app.route('/models2/history')
def history():
    # 📊 RÉCUPÉRER L'HISTORIQUE DEPUIS LA BASE DE DONNÉES
    predictions = get_all_predictions()
    stats = get_statistics()
    return render_template('history.html', predictions=predictions, stats=stats)

@app.route('/models2/dashboard')
def dashboard():
    """Dashboard avec statistiques et visualisations"""
    predictions = get_all_predictions()
    stats = get_statistics()
    
    # Statistiques avancées
    advanced_stats = get_advanced_statistics()
    
    return render_template('dashboard.html', 
                          predictions=predictions, 
                          stats=stats,
                          advanced_stats=advanced_stats)

@app.route('/models2/view/<int:prediction_id>')
def view_prediction(prediction_id):
    """Voir les détails d'une prédiction spécifique"""
    prediction = get_prediction_by_id(prediction_id)
    if prediction:
        return render_template('result.html', prediction=prediction)
    else:
        return render_template('error.html', error="Prédiction non trouvée")

@app.route('/models3')
def models3():
    return render_template('models3.html')

@app.route('/models3/predict', methods=['POST'])
def predict_heart():
    """Prédiction de maladie cardiaque avec le modèle XGBoost"""
    if request.method == 'POST':
        try:
            # Vérifier si le modèle est chargé
            if MODEL_DATA is None:
                error_message = "❌ Modèle non chargé. Veuillez exécuter train_model.py d'abord."
                return render_template('error.html', error=error_message)
            
            # Préparer les données du formulaire
            data_json = {
                "General_Health": request.form.get('General_Health', 'Good'),
                "Checkup": request.form.get('Checkup', 'Within the past year'),
                "Exercise": request.form.get('Exercise', 'Yes'),
                "Skin_Cancer": request.form.get('Skin_Cancer', 'No'),
                "Other_Cancer": request.form.get('Other_Cancer', 'No'),
                "Depression": request.form.get('Depression', 'No'),
                "Diabetes": request.form.get('Diabetes', 'No'),
                "Arthritis": request.form.get('Arthritis', 'No'),
                "Sex": request.form.get('Sex', 'Female'),
                "Age_Category": request.form.get('Age_Category', '55-59'),
                "Height_(cm)": float(request.form.get('Height_(cm)', 170)),
                "Weight_(kg)": float(request.form.get('Weight_(kg)', 75)),
                "BMI": float(request.form.get('BMI', 25.5)),
                "Smoking_History": request.form.get('Smoking_History', 'No'),
                "Alcohol_Consumption": float(request.form.get('Alcohol_Consumption', 0)),
                "Fruit_Consumption": float(request.form.get('Fruit_Consumption', 30)),
                "Green_Vegetables_Consumption": float(request.form.get('Green_Vegetables_Consumption', 16)),
                "FriedPotato_Consumption": float(request.form.get('FriedPotato_Consumption', 4))
            }
            
            print("[INFO] Donnees recues du formulaire (Heart Disease):", json.dumps(data_json, indent=2))
            
            # ============= PRÉDICTION AVEC LE MODÈLE LOCAL =============
            model = MODEL_DATA['model']
            feature_names = MODEL_DATA['feature_names']
            
            # Créer un DataFrame avec les features dans le bon ordre
            import pandas as pd
            from sklearn.preprocessing import LabelEncoder
            
            input_df = pd.DataFrame([data_json])
            
            # ============= ENCODAGE DES VARIABLES CATÉGORIELLES =============
            # Encoder les colonnes de type object (texte) en numérique
            le = LabelEncoder()
            categorical_columns = input_df.select_dtypes(include=['object']).columns
            
            for col in categorical_columns:
                if col in input_df.columns:
                    input_df[col] = le.fit_transform(input_df[col].astype(str))
            
            print(f"[OK] Variables encodees : {list(categorical_columns)}")
            print(f"[INFO] Donnees apres encodage : {input_df.to_dict('records')[0]}")
            
            # S'assurer que toutes les colonnes nécessaires sont présentes
            for col in feature_names:
                if col not in input_df.columns:
                    input_df[col] = 0
            
            # Réorganiser les colonnes dans l'ordre d'entraînement
            input_df = input_df[feature_names]
            
            # Faire la prédiction
            prediction_value = int(model.predict(input_df)[0])
            prediction_proba = float(model.predict_proba(input_df)[0][1])
            
            print(f"[OK] Prediction: {prediction_value} (probabilite: {prediction_proba:.3f})")
            
            # Interpréter le résultat
            if prediction_value == 1:
                heart_status = "Risque de maladie cardiaque"
                risk_level = "Élevé"
                status_color = "élevé"
            else:
                heart_status = "Pas de risque détecté"
                risk_level = "Faible"
                status_color = "faible"
            
            # Créer l'objet de prédiction
            prediction = {
                'date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'prediction_value': prediction_value,
                'heart_status': heart_status,
                'diabetes_status': heart_status,  # Pour compatibilité avec save_prediction
                'risk_level': risk_level,
                'status_color': status_color,
                'probability': f"{prediction_proba*100:.1f}%",
                'data': data_json
            }
            
            # 💾 SAUVEGARDER DANS LA BASE DE DONNÉES
            # Note: Adapter la fonction save_prediction pour supporter les nouvelles colonnes
            # Pour l'instant, on affiche juste le résultat
            
            return render_template('result_heart.html', prediction=prediction)
                
        except ValueError as e:
            error_message = f"❌ Erreur de validation des données: {str(e)}"
            return render_template('error.html', error=error_message)
        except Exception as e:
            error_message = f"❌ Erreur inattendue: {str(e)}\n\nAssurez-vous que train_model.py a été exécuté avec succès."
            return render_template('error.html', error=error_message)
    
    return redirect(url_for('models3'))

@app.route('/models3/history')
def history_heart():
    """Historique des prédictions de maladie cardiaque"""
    # Pour l'instant, utilise la même base de données
    predictions = get_all_predictions()
    stats = get_statistics()
    return render_template('history.html', predictions=predictions, stats=stats)

@app.route('/models3/dashboard')
def dashboard_heart():
    """Dashboard pour les prédictions de maladie cardiaque"""
    predictions = get_all_predictions()
    stats = get_statistics()
    advanced_stats = get_advanced_statistics()
    
    return render_template('dashboard.html', 
                          predictions=predictions, 
                          stats=stats,
                          advanced_stats=advanced_stats)

@app.route('/models4')
def models4():
    return render_template('models4.html')

@app.route('/models4/history')
def history_segmentation():
    """Historique des segmentations K-Prototypes"""
    segmentations = get_all_segmentations()
    
    # Calculer les statistiques
    stats = {
        'total': len(segmentations),
        'haut_risque': sum(1 for s in segmentations if s['cluster'] == 0),
        'modere': sum(1 for s in segmentations if s['cluster'] == 1),
        'faible': sum(1 for s in segmentations if s['cluster'] == 2)
    }
    
    return render_template('history_segmentation.html', segmentations=segmentations, stats=stats)

@app.route('/predict_diabetes', methods=['POST'])
def predict_diabetes():
    """API de prédiction K-Prototypes pour models4"""
    if not KPROTOTYPES_DATA:
        return jsonify({'success': False, 'error': 'Modèle non chargé'}), 500
    
    try:
        data = request.get_json()
        
        print(f"\n[INFO] Prediction: BMI={data.get('BMI')}, HighBP={data.get('HighBP')}")
        
        # Créer DataFrame
        input_data = pd.DataFrame([{
            'HighBP': int(data.get('HighBP', 0)),
            'HighChol': int(data.get('HighChol', 0)),
            'BMI': float(data.get('BMI', 25)),
            'Smoker': int(data.get('Smoker', 0)),
            'HvyAlcoholConsump': int(data.get('HvyAlcoholConsump', 0)),
            'HeartDiseaseorAttack': int(data.get('HeartDiseaseorAttack', 0)),
            'GenHlth': int(data.get('GenHlth', 3))
        }])
        
        # Standardiser
        scaler = KPROTOTYPES_DATA['scaler']
        numerical_cols = KPROTOTYPES_DATA['numerical_cols']
        features = KPROTOTYPES_DATA['features']
        categorical_indices = KPROTOTYPES_DATA['categorical_indices']
        cluster_profiles = KPROTOTYPES_DATA['cluster_profiles']
        kprototypes_model = KPROTOTYPES_DATA['model']
        
        input_data[numerical_cols] = scaler.transform(input_data[numerical_cols])
        X_input = input_data[features].values
        
        # Prédire
        cluster = int(kprototypes_model.predict(X_input, categorical=categorical_indices)[0])
        
        # Score de risque
        risk_score = (
            int(data.get('HighBP', 0)) * 2.5 +
            int(data.get('HighChol', 0)) * 2.0 +
            (float(data.get('BMI', 25)) > 30) * 3.0 +
            (float(data.get('BMI', 25)) > 35) * 1.5 +
            int(data.get('Smoker', 0)) * 1.5 +
            int(data.get('HvyAlcoholConsump', 0)) * 1.0 +
            int(data.get('HeartDiseaseorAttack', 0)) * 3.5 +
            int(data.get('GenHlth', 3)) * 1.0
        )
        
        # Taux de diabète
        diabetes_risk = cluster_profiles['Diabetes_binary'][cluster] * 100
        
        # Config clusters
        CLUSTER_INFO = {
            0: {"name": "Haut Risque", "color": "#ef4444"},
            1: {"name": "Risque Modéré", "color": "#f59e0b"},
            2: {"name": "Faible Risque", "color": "#10b981"}
        }
        
        print(f"[OK] Cluster {cluster}, Risque {diabetes_risk:.1f}%\n")
        
        # Sauvegarder dans la base de données
        segmentation_data = {
            'HighBP': int(data.get('HighBP', 0)),
            'HighChol': int(data.get('HighChol', 0)),
            'BMI': float(data.get('BMI', 25)),
            'Smoker': int(data.get('Smoker', 0)),
            'HvyAlcoholConsump': int(data.get('HvyAlcoholConsump', 0)),
            'HeartDiseaseorAttack': int(data.get('HeartDiseaseorAttack', 0)),
            'GenHlth': int(data.get('GenHlth', 3)),
            'cluster': cluster,
            'cluster_name': CLUSTER_INFO[cluster]['name'],
            'color': CLUSTER_INFO[cluster]['color'],
            'risk_score': round(risk_score, 2),
            'diabetes_risk': round(diabetes_risk, 1)
        }
        
        save_segmentation(segmentation_data)
        
        return jsonify({
            'success': True,
            'cluster': cluster,
            'cluster_name': CLUSTER_INFO[cluster]['name'],
            'color': CLUSTER_INFO[cluster]['color'],
            'risk_score': round(risk_score, 2),
            'diabetes_risk': round(diabetes_risk, 1)
        })
        
    except Exception as e:
        print(f"[ERROR] Erreur: {e}\n")
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/models5', methods=['GET', 'POST'])
def models5():
    """Route pour le Health Clustering"""
    result = None
    
    if request.method == 'POST':
        try:
            # Vérifier si le modèle est chargé
            if HEALTH_CLUSTERING_DATA is None:
                error_message = "❌ Modèle non chargé. Veuillez placer model.pkl dans le dossier."
                return render_template('error.html', error=error_message)
            
            # Récupérer les données du formulaire
            kp = HEALTH_CLUSTERING_DATA['model']
            all_cols = HEALTH_CLUSTERING_DATA['all_cols']
            num_cols = HEALTH_CLUSTERING_DATA['num_cols']
            cat_cols = HEALTH_CLUSTERING_DATA['cat_cols']
            cat_idx = HEALTH_CLUSTERING_DATA['cat_idx']
            cluster_labels = HEALTH_CLUSTERING_DATA['cluster_labels']
            
            # Préparer les données
            data = [request.form.get(col, '0') for col in all_cols]
            df_input = pd.DataFrame([data], columns=all_cols)
            
            # Convertir les types
            for c in num_cols:
                df_input[c] = pd.to_numeric(df_input[c], errors='coerce').fillna(0).astype(float)
            for c in cat_cols:
                df_input[c] = df_input[c].astype(str)
            
            # Faire la prédiction
            label = kp.predict(df_input.values, categorical=cat_idx)[0]
            result = cluster_labels.get(int(label), f"Cluster inconnu ({label})")
            
            print(f"[OK] Health Clustering Prediction: Cluster {label} - {result}")
            
            # Sauvegarder dans la base de données
            clustering_data = {
                'AGE': float(df_input['AGE'].iloc[0]),
                'ANNUALCONTRIBUTION': float(df_input['ANNUALCONTRIBUTION'].iloc[0]),
                'ANNUALCLAIMAMOUNT': float(df_input['ANNUALCLAIMAMOUNT'].iloc[0]),
                'UNITSTOTAL': float(df_input['UNITSTOTAL'].iloc[0]),
                'ADHERENCE': str(df_input['ADHERENCE'].iloc[0]),
                'GENDER_M': str(df_input['GENDER_M'].iloc[0]),
                'SCHEMETYPE_MEDIUM': str(df_input['SCHEMETYPE_MEDIUM'].iloc[0]),
                'SCHEMETYPE_PREMIUM': str(df_input['SCHEMETYPE_PREMIUM'].iloc[0]),
                'DIAGNOSIS_HYPERTENSION': str(df_input['DIAGNOSIS_HYPERTENSION'].iloc[0]),
                'COVERTYPE_STANDARD': str(df_input['COVERTYPE_STANDARD'].iloc[0]),
                'COMORBIDITY_NO_COMORBIDITY': str(df_input['COMORBIDITY_NO_COMORBIDITY'].iloc[0]),
                'COMPLICATIONDEVELOPMENT_NO_COMPLICATION': str(df_input['COMPLICATIONDEVELOPMENT_NO_COMPLICATION'].iloc[0]),
                'cluster': int(label),
                'cluster_name': result
            }
            
            save_health_clustering(clustering_data)
            
        except Exception as e:
            error_message = f"❌ Erreur lors de la prédiction: {str(e)}"
            import traceback
            traceback.print_exc()
            return render_template('error.html', error=error_message)
    
    # Passer les colonnes au template
    if HEALTH_CLUSTERING_DATA:
        all_cols = HEALTH_CLUSTERING_DATA['all_cols']
        cat_cols = HEALTH_CLUSTERING_DATA['cat_cols']
        model_loaded = True
    else:
        # Colonnes par défaut si le modèle n'est pas chargé
        all_cols = ["AGE", "ANNUALCONTRIBUTION", "ANNUALCLAIMAMOUNT", "UNITSTOTAL", 
                    "ADHERENCE", "GENDER_M", "SCHEMETYPE_MEDIUM", "SCHEMETYPE_PREMIUM",
                    "DIAGNOSIS_HYPERTENSION", "COVERTYPE_STANDARD",
                    "COMORBIDITY_NO_COMORBIDITY", "COMPLICATIONDEVELOPMENT_NO_COMPLICATION"]
        cat_cols = ["ADHERENCE", "GENDER_M", "SCHEMETYPE_MEDIUM", "SCHEMETYPE_PREMIUM",
                    "DIAGNOSIS_HYPERTENSION", "COVERTYPE_STANDARD",
                    "COMORBIDITY_NO_COMORBIDITY", "COMPLICATIONDEVELOPMENT_NO_COMPLICATION"]
        model_loaded = False
    
    return render_template('models5.html', result=result, all_cols=all_cols, cat_cols=cat_cols, model_loaded=model_loaded)

@app.route('/models5/history')
def history_health_clustering():
    """Historique des prédictions Health Clustering"""
    clusterings = get_all_health_clustering()
    
    # Calculer les statistiques
    stats = {
        'total': len(clusterings),
        'cluster_0': sum(1 for c in clusterings if c['cluster'] == 0),
        'cluster_1': sum(1 for c in clusterings if c['cluster'] == 1),
        'cluster_2': sum(1 for c in clusterings if c['cluster'] == 2),
        'cluster_3': sum(1 for c in clusterings if c['cluster'] == 3)
    }
    
    return render_template('history_health_clustering.html', clusterings=clusterings, stats=stats)

@app.route('/models6')
def models6():
    return render_template('models6.html')

@app.route('/about')
def about():
    return render_template('about.html')

if __name__ == '__main__':
    # Initialiser la base de données au démarrage
    init_database()
    
    print("[OK] Demarrage de l'application Flask...")
    print(f"[INFO] API configuree: {API_PREDICTION_URL}")
    print(f"[INFO] Base de donnees: {DATABASE_PATH}")
    print("[OK] Application accessible sur: http://127.0.0.1:5001")
    print("=" * 60)
    app.run(debug=True, port=5001)