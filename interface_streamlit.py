import streamlit as st
import requests
import pandas as pd

st.set_page_config(
    page_title="Prédiction affluence en Gare SNCF",
    layout="centered",
    initial_sidebar_state="expanded"
)

# --- Chargement unique des données et mapping gare → code postal ---
try:
    df = pd.read_csv("SNCF_Data_Cleaned_with_Weather.csv", sep=";", encoding="utf-8")
    gares = sorted(df['Nom Gare'].dropna().unique())
    gare_to_cp = df.groupby('Nom Gare')['Code postal'].agg(
        lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0]
    ).to_dict()
except Exception as e:
    st.error(f"Échec du chargement du fichier SNCF_Data_Cleaned_with_Weather.csv : {e}")
    gares = []
    gare_to_cp = {}

# --- CSS custom...

st.markdown("""
<style>
    .title {
        font-size:38px;
        font-weight:bold;
        color:#2E86C1;
        margin-bottom: 15px;
    }
    .section-header {
        font-size:22px;
        font-weight:600;
        color:#117A65;
        margin-top:25px;
        margin-bottom:10px;
        border-bottom: 2px solid #117A65;
        padding-bottom: 5px;
    }
    .stButton>button {
        background-color: #117A65;
        color: white;
        height: 40px;
        width: 100%;
        font-size: 18px;
        font-weight: bold;
        border-radius: 8px;
        transition: background-color 0.3s ease;
    }
    .stButton>button:hover {
        background-color: #145A40;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="title">Prédiction de l’affluence SNCF</div>', unsafe_allow_html=True)

with st.form(key='prediction_form'):
    st.markdown('<div class="section-header">Informations de la journée</div>', unsafe_allow_html=True)
    if gares:
        nom_gare = st.selectbox('Nom Gare', gares)
        code_postal = gare_to_cp.get(nom_gare, "")
        st.text_input('Code postal', value=code_postal, disabled=True)
    else:
        nom_gare = st.text_input('Nom de la gare')
        code_postal = st.text_input('Code postal')  # Si plus de mapping, on laisse saisir

    type_jour = st.selectbox('Type de jour', ['JOB', 'DIM', 'SAM'])
    saison = st.selectbox('Saison', ['hiver', 'printemps', 'été', 'automne'])
    tranche_horaire = st.selectbox('Tranche horaire', [
        'Avant 6h', 'De 6h à 10h', 'De 10h à 16h', 'Après 20h'
    ])

    st.markdown('<div class="section-header">Conditions météo</div>', unsafe_allow_html=True)
    temperature = st.number_input('Température moyenne (°C)', format="%.1f")
    humidity = st.number_input('Humidité (%)', format="%.1f")
    precipitations = st.number_input('Précipitations (mm)', format="%.1f")

    st.markdown('<div class="section-header">Informations additionnelles</div>', unsafe_allow_html=True)
    taux_ponctualite = st.number_input('Taux de ponctualité', format="%.1f")

    submit_button = st.form_submit_button('Prédire')

if submit_button:
    # Validation
    if not nom_gare or not code_postal:
        st.error("Veuillez renseigner le nom de la gare et le code postal.")
    else:
        try:
            code_postal_final = int(code_postal)
        except Exception:
            st.error("Le code postal doit être un entier valide.")
            st.stop()

        input_data = {
            'Type jour': type_jour,
            'Saison': saison,
            'Tranche horaire': tranche_horaire,
            'Nom Gare': nom_gare,
            'Température moyenne (°C)': temperature,
            'Humidité (%)': humidity,
            'Précipitations (mm)': precipitations,
            'Code postal': code_postal_final,
            'Taux de ponctualité': taux_ponctualite
        }
        with st.spinner("Prédiction en cours..."):
            try:
                response = requests.post("http://localhost:5000/predict", json=input_data, timeout=5)
                if response.status_code == 200:
                    prediction = response.json().get('prediction', None)
                    if prediction is not None:
                        st.success(f"Nombre de voyageurs attendus  : {prediction:,.0f}")
                        # st.write("Variables saisies:", input_data)
                    else:
                        st.error("La réponse de l'API est invalide.")
                else:
                    err_detail = response.json().get('error', '')
                    st.error(f"Erreur {response.status_code} : {err_detail}")
            except requests.exceptions.Timeout:
                st.error("Le serveur n'a pas répondu à temps.")
            except requests.exceptions.ConnectionError:
                st.error("Impossible de se connecter à l'API Flask. Vérifiez que le serveur est démarré.")
            except Exception as e:
                st.error(f"Une erreur inattendue est survenue: {e}")

st.markdown(
    "<hr style='margin-top:40px;margin-bottom:8px'>"
    "<div style='text-align:center; color: #888;'>"
    "© 2025 Yann Brad TSOBGNI. Tous droits réservés."
    "</div>",
    unsafe_allow_html=True
)
