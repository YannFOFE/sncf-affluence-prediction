from flask import Flask, request, jsonify
import pandas as pd
import joblib
import os

app = Flask(__name__)

MODEL_PATH = 'random_forest_modele_final_SNCF.pkl'
ENCODERS = {
    'Type jour': 'encoder_Type jour.pkl',
    'Saison': 'encoder_Saison.pkl',
    'Tranche horaire': 'encoder_Tranche horaire.pkl',
    'Nom Gare': 'encoder_Nom Gare.pkl',
    'Ligne': 'encoder_Ligne.pkl',
    'Axe': 'encoder_Axe.pkl',
    'Code postal': 'encoder_Code postal.pkl'
}

FEATURES_ORDER = [
    "Type jour",
    "Température moyenne (°C)",
    "Humidité (%)",
    "Précipitations (mm)",
    "Code postal",
    "Taux de ponctualité",
    "Tranche horaire",
    "Saison"
]

model = joblib.load(MODEL_PATH)

def apply_encoders_explicit(df):
    for col, filename in ENCODERS.items():
        # Vérifier la colonne et le fichier existant
        if col in df.columns:
            encoder = joblib.load(filename)
            try:
                df[col] = encoder.transform(df[col].astype(str))
            except Exception as e:
                raise ValueError(f"Erreur encodage '{col}': {e}")
    return df

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    # Vérification
    missing = [col for col in FEATURES_ORDER if col not in data]
    if missing:
        return jsonify({"error": f"Colonnes manquantes: {missing}"}), 400
    # Mettre sous forme de DataFrame
    df = pd.DataFrame([data])
    # Encodage
    try:
        df_encoded = apply_encoders_explicit(df)
    except Exception as e:
        return jsonify({"error": str(e)}), 400
    # Attention à l’ordre attendu par le modèle
    X_pred = df_encoded[FEATURES_ORDER]
    # Prédiction
    prediction = model.predict(X_pred)
    return jsonify({'prediction': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
