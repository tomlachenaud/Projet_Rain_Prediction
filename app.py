"""
Application de Prédiction de Pluie — Australie
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG PAGE
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Rain Predictor — Australie",
    page_icon="🌦️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# CSS PERSONNALISÉ
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono:wght@400;700&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --rain-blue: #1a6fe0;
    --rain-dark: #0d1b2a;
    --rain-mid: #1b2d45;
    --rain-light: #e8f1fb;
    --sun-yellow: #f5c842;
    --danger-red: #e8455a;
    --success-green: #22c55e;
    --text-primary: #f0f4ff;
    --text-secondary: #8fa8cc;
    --card-bg: rgba(27, 45, 69, 0.85);
    --border: rgba(100, 150, 220, 0.2);
}

/* Background général */
.stApp {
    background: linear-gradient(135deg, #0d1b2a 0%, #0f2340 50%, #0a1628 100%);
    font-family: 'DM Sans', sans-serif;
}

/* Header principal */
.main-header {
    text-align: center;
    padding: 2rem 0 1rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
}
.main-header h1 {
    font-family: 'Space Mono', monospace;
    font-size: 2.4rem;
    color: var(--text-primary);
    letter-spacing: -1px;
    margin: 0;
}
.main-header p {
    color: var(--text-secondary);
    font-size: 1rem;
    margin-top: 0.4rem;
}

/* Cards */
.metric-card {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    backdrop-filter: blur(10px);
}

/* Proba gauge */
.proba-display {
    font-family: 'Space Mono', monospace;
    font-size: 3.5rem;
    font-weight: 700;
    text-align: center;
    padding: 1rem 0;
}

/* Badge résultat */
.result-badge {
    display: inline-block;
    padding: 0.5rem 1.5rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 1.1rem;
    letter-spacing: 0.5px;
}
.result-rain {
    background: rgba(26, 111, 224, 0.25);
    color: #74b3ff;
    border: 1px solid rgba(26, 111, 224, 0.5);
}
.result-sun {
    background: rgba(245, 200, 66, 0.2);
    color: #f5c842;
    border: 1px solid rgba(245, 200, 66, 0.4);
}

/* Section titles */
.section-title {
    font-family: 'Space Mono', monospace;
    font-size: 1rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 1px solid var(--border);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: var(--rain-mid) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: var(--text-secondary) !important;
    font-size: 0.85rem !important;
}

/* Widgets */
.stSlider > div > div > div > div {
    background: var(--rain-blue) !important;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    background: transparent;
    border-bottom: 1px solid var(--border);
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-secondary);
    font-family: 'Space Mono', monospace;
    font-size: 0.8rem;
    letter-spacing: 1px;
    padding: 0.75rem 1.5rem;
    border-radius: 0;
}
.stTabs [aria-selected="true"] {
    color: var(--text-primary) !important;
    border-bottom: 2px solid var(--rain-blue) !important;
    background: transparent !important;
}

/* Metric overrides */
[data-testid="stMetric"] {
    background: var(--card-bg);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1rem;
}
[data-testid="stMetricValue"] {
    font-family: 'Space Mono', monospace;
    color: var(--text-primary) !important;
}
[data-testid="stMetricLabel"] {
    color: var(--text-secondary) !important;
}

/* Info box */
.info-box {
    background: rgba(26, 111, 224, 0.1);
    border: 1px solid rgba(26, 111, 224, 0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #a8c8ff;
    font-size: 0.9rem;
    margin: 0.5rem 0;
}
.warn-box {
    background: rgba(245, 200, 66, 0.1);
    border: 1px solid rgba(245, 200, 66, 0.3);
    border-radius: 10px;
    padding: 1rem 1.2rem;
    color: #f5d980;
    font-size: 0.9rem;
    margin: 0.5rem 0;
}

/* Override streamlit defaults for dark theme */
p, li, span { color: var(--text-primary); }
label { color: var(--text-secondary) !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# CHARGEMENT DU MODÈLE
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    try:
        model = joblib.load("weather_model.pkl")
        scaler = joblib.load("scaler.pkl")
        medians = pd.read_csv("medians.csv", index_col=0).squeeze()
        return model, scaler, medians, True
    except FileNotFoundError as e:
        return None, None, None, False

model, scaler, medians, model_loaded = load_model()


# ─────────────────────────────────────────────
# CONSTANTES — Colonnes du modèle
# ─────────────────────────────────────────────
WIND_DIRS = ['N', 'NNE', 'NE', 'ENE', 'E', 'ESE', 'SE', 'SSE',
             'S', 'SSW', 'SW', 'WSW', 'W', 'WNW', 'NW', 'NNW']
WIND_TO_ANGLE = {d: i * (360/16) for i, d in enumerate(WIND_DIRS)}

LOCATIONS = [
    'Adelaide', 'Albany', 'Albury', 'AliceSprings', 'BadgerysCreek',
    'Ballarat', 'Bendigo', 'Brisbane', 'Cairns', 'Canberra',
    'Cobar', 'CoffsHarbour', 'Dartmoor', 'Darwin', 'GoldCoast',
    'Hobart', 'Katherine', 'Launceston', 'Melbourne', 'MelbourneAirport',
    'Mildura', 'Moree', 'MountGambier', 'MountGinini', 'Newcastle',
    'Nhil', 'NorahHead', 'NorfolkIsland', 'Nuriootpa', 'PearceRAAF',
    'Penrith', 'Perth', 'PerthAirport', 'Portland', 'Richmond',
    'Sale', 'SalmonGums', 'Sydney', 'SydneyAirport', 'Townsville',
    'Tuggeranong', 'Uluru', 'WaggaWagga', 'Walpole', 'Watsonia',
    'Williamtown', 'Witchcliffe', 'Wollongong', 'Woomera'
]

SEASONS = {'Summer': 0, 'Autumn': 1, 'Winter': 2, 'Spring': 3}

def get_season(month):
    if month in [12, 1, 2]: return 'Summer'
    elif month in [3, 4, 5]: return 'Autumn'
    elif month in [6, 7, 8]: return 'Winter'
    else: return 'Spring'

def encode_wind(direction):
    angle = WIND_TO_ANGLE.get(direction, 0)
    return np.sin(np.radians(angle)), np.cos(np.radians(angle))

def build_feature_vector(params):
# Reconstruit le vecteur de features identique à celui du notebook.
    month = params['month']
    season = get_season(month)
    
    wind_gust_sin, wind_gust_cos = encode_wind(params['wind_gust_dir'])
    wind_9am_sin, wind_9am_cos = encode_wind(params['wind_dir_9am'])
    wind_3pm_sin, wind_3pm_cos = encode_wind(params['wind_dir_3pm'])

    features = {
        # Brutes
        'MinTemp': params['min_temp'],
        'MaxTemp': params['max_temp'],
        'Rainfall': params['rainfall'],
        'Evaporation': params['evaporation'],
        'Sunshine': params['sunshine'],
        'WindGustSpeed': params['wind_gust_speed'],
        'WindSpeed9am': params['wind_speed_9am'],
        'WindSpeed3pm': params['wind_speed_3pm'],
        'Humidity9am': params['humidity_9am'],
        'Humidity3pm': params['humidity_3pm'],
        'Pressure9am': params['pressure_9am'],
        'Pressure3pm': params['pressure_3pm'],
        'Cloud9am': params['cloud_9am'],
        'Cloud3pm': params['cloud_3pm'],
        'Temp9am': params['temp_9am'],
        'Temp3pm': params['temp_3pm'],
        'RainToday_bin': 1 if params['rain_today'] == 'Oui' else 0,
        # Temporelles
        'Year': params['year'],
        'Month': month,
        'Day': params['day'],
        'DayOfWeek': params['day_of_week'],
        'WeekOfYear': params['week_of_year'],
        # Dérivées
        'TempRange': params['max_temp'] - params['min_temp'],
        'TempDiff_9am_3pm': params['temp_3pm'] - params['temp_9am'],
        'HumidityDiff': params['humidity_9am'] - params['humidity_3pm'],
        'PressureDiff': params['pressure_9am'] - params['pressure_3pm'],
        'WindSpeedDiff': params['wind_speed_3pm'] - params['wind_speed_9am'],
        'AvgTemp': (params['temp_9am'] + params['temp_3pm']) / 2,
        'AvgHumidity': (params['humidity_9am'] + params['humidity_3pm']) / 2,
        'AvgPressure': (params['pressure_9am'] + params['pressure_3pm']) / 2,
        'AvgWindSpeed': (params['wind_speed_9am'] + params['wind_speed_3pm']) / 2,
        # Encodages
        'Location_encoded': LOCATIONS.index(params['location']) if params['location'] in LOCATIONS else 0,
        'Season_encoded': SEASONS.get(season, 0),
        'WindGustDir_sin': wind_gust_sin,
        'WindGustDir_cos': wind_gust_cos,
        'WindDir9am_sin': wind_9am_sin,
        'WindDir9am_cos': wind_9am_cos,
        'WindDir3pm_sin': wind_3pm_sin,
        'WindDir3pm_cos': wind_3pm_cos,
    }

    # Aligner sur les colonnes du modèle si on a les médianes
    if medians is not None:
        ordered = {}
        for col in medians.index:
            ordered[col] = features.get(col, medians.get(col, 0))
        return pd.DataFrame([ordered])
    else:
        return pd.DataFrame([features])


def predict(params):
    """Retourne la probabilité de pluie."""
    if not model_loaded:
        return np.random.uniform(0.1, 0.9)  # Demo mode
    X = build_feature_vector(params)
    proba = model.predict_proba(X)[0][1]
    return float(proba)


# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>RAIN PREDICTOR</h1>
    <p>Prédiction météo par Machine Learning · Dataset Australie · XGBoost</p>
</div>
""", unsafe_allow_html=True)

if not model_loaded:
    st.markdown("""
    <div class="warn-box">
    ⚠️ <strong>Mode démonstration</strong> — Les fichiers <code>weather_model.pkl</code>, 
    <code>scaler.pkl</code> et <code>medians.csv</code> n'ont pas été trouvés dans le dossier courant.
    Placez-les au même endroit que ce fichier <code>app.py</code> et relancez l'application.
    Les probabilités affichées sont simulées.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# SIDEBAR — PARAMÈTRES MÉTÉO
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="section-title">📍 Localisation & Date</p>', unsafe_allow_html=True)

    location = st.selectbox("Ville", LOCATIONS, index=LOCATIONS.index('Sydney'))
    col_d1, col_d2, col_d3 = st.columns(3)
    with col_d1:
        day = st.number_input("Jour", 1, 31, 15)
    with col_d2:
        month = st.number_input("Mois", 1, 12, 6)
    with col_d3:
        year = st.number_input("Année", 2008, 2025, 2023)

    day_of_week = (pd.Timestamp(year=year, month=month, day=day).dayofweek)
    week_of_year = pd.Timestamp(year=year, month=month, day=day).isocalendar()[1]

    st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌡️ Températures (°C)</p>', unsafe_allow_html=True)
    min_temp = st.slider("Temp. Min", -10.0, 35.0, 12.0, 0.5)
    max_temp = st.slider("Temp. Max", -5.0, 50.0, 23.0, 0.5)
    temp_9am = st.slider("Temp. à 9h", -10.0, 40.0, 15.0, 0.5)
    temp_3pm = st.slider("Temp. à 15h", -5.0, 45.0, 21.0, 0.5)

    st.markdown('<p class="section-title" style="margin-top:1.5rem;">💧 Précipitations & Humidité</p>', unsafe_allow_html=True)
    rainfall = st.slider("Pluie (mm)", 0.0, 200.0, 0.0, 0.5)
    rain_today = st.radio("A-t-il plu aujourd'hui ?", ['Non', 'Oui'], horizontal=True)
    humidity_9am = st.slider("Humidité 9h (%)", 0, 100, 70)
    humidity_3pm = st.slider("Humidité 15h (%)", 0, 100, 55)
    evaporation = st.slider("Évaporation (mm)", 0.0, 30.0, 5.0, 0.5)

    st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌬️ Vent</p>', unsafe_allow_html=True)
    wind_gust_speed = st.slider("Rafale max (km/h)", 0, 150, 35)
    wind_speed_9am = st.slider("Vent 9h (km/h)", 0, 100, 15)
    wind_speed_3pm = st.slider("Vent 15h (km/h)", 0, 100, 20)
    wind_gust_dir = st.selectbox("Dir. rafale", WIND_DIRS, index=8)
    wind_dir_9am = st.selectbox("Dir. vent 9h", WIND_DIRS, index=8)
    wind_dir_3pm = st.selectbox("Dir. vent 15h", WIND_DIRS, index=6)

    st.markdown('<p class="section-title" style="margin-top:1.5rem;">🌤️ Atmosphère</p>', unsafe_allow_html=True)
    pressure_9am = st.slider("Pression 9h (hPa)", 980.0, 1040.0, 1015.0, 0.5)
    pressure_3pm = st.slider("Pression 15h (hPa)", 980.0, 1040.0, 1012.0, 0.5)
    cloud_9am = st.slider("Nuages 9h (octants)", 0, 8, 4)
    cloud_3pm = st.slider("Nuages 15h (octants)", 0, 8, 5)
    sunshine = st.slider("Ensoleillement (h)", 0.0, 14.0, 6.0, 0.5)


# ─────────────────────────────────────────────
# PARAMÈTRES COURANTS
# ─────────────────────────────────────────────
base_params = dict(
    location=location, year=year, month=month, day=day,
    day_of_week=day_of_week, week_of_year=week_of_year,
    min_temp=min_temp, max_temp=max_temp, temp_9am=temp_9am, temp_3pm=temp_3pm,
    rainfall=rainfall, rain_today=rain_today,
    humidity_9am=humidity_9am, humidity_3pm=humidity_3pm,
    evaporation=evaporation, sunshine=sunshine,
    wind_gust_speed=wind_gust_speed, wind_speed_9am=wind_speed_9am,
    wind_speed_3pm=wind_speed_3pm, wind_gust_dir=wind_gust_dir,
    wind_dir_9am=wind_dir_9am, wind_dir_3pm=wind_dir_3pm,
    pressure_9am=pressure_9am, pressure_3pm=pressure_3pm,
    cloud_9am=cloud_9am, cloud_3pm=cloud_3pm,
)

base_proba = predict(base_params)


# ─────────────────────────────────────────────
# TABS PRINCIPAUX
# ─────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs([
    "📊  PRÉDICTION",
    "🔁  SCÉNARIOS WHAT-IF",
    "📈  SENSIBILITÉ"
])


# ══════════════════════════════════════════════
# TAB 1 — PRÉDICTION
# ══════════════════════════════════════════════
with tab1:
    col_gauge, col_details = st.columns([1, 1.8], gap="large")

    with col_gauge:
        st.markdown('<p class="section-title">Probabilité de pluie demain</p>', unsafe_allow_html=True)

        # Gauge Plotly
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=base_proba * 100,
            number={'suffix': "%", 'font': {'size': 48, 'color': '#f0f4ff', 'family': 'Space Mono'}},
            gauge={
                'axis': {'range': [0, 100], 'tickcolor': '#8fa8cc', 'tickfont': {'color': '#8fa8cc', 'size': 11}},
                'bar': {'color': '#1a6fe0' if base_proba > 0.5 else '#f5c842', 'thickness': 0.3},
                'bgcolor': 'rgba(27,45,69,0.5)',
                'borderwidth': 0,
                'steps': [
                    {'range': [0, 30], 'color': 'rgba(245,200,66,0.15)'},
                    {'range': [30, 60], 'color': 'rgba(100,150,220,0.1)'},
                    {'range': [60, 100], 'color': 'rgba(26,111,224,0.2)'},
                ],
                'threshold': {
                    'line': {'color': '#e8455a', 'width': 3},
                    'thickness': 0.85,
                    'value': 50
                }
            }
        ))
        fig_gauge.update_layout(
            paper_bgcolor='rgba(0,0,0,0)',
            plot_bgcolor='rgba(0,0,0,0)',
            height=280,
            margin=dict(l=20, r=20, t=20, b=10)
        )
        st.plotly_chart(fig_gauge, use_container_width=True, config={'displayModeBar': False})

        # Badge résultat
        if base_proba >= 0.5:
            verdict = "🌧️ PLUIE PROBABLE"
            badge_class = "result-rain"
        else:
            verdict = "☀️ PAS DE PLUIE"
            badge_class = "result-sun"

        st.markdown(f"""
        <div style="text-align:center; margin-top:-0.5rem;">
            <span class="result-badge {badge_class}">{verdict}</span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Confiance
        confidence = abs(base_proba - 0.5) * 2 * 100
        conf_label = "Très élevée" if confidence > 70 else ("Élevée" if confidence > 40 else ("Modérée" if confidence > 20 else "Faible"))
        st.metric("Confiance du modèle", f"{confidence:.0f}%", help=conf_label)
        st.caption(f"Niveau : **{conf_label}**")

    with col_details:
        st.markdown('<p class="section-title">Récapitulatif des paramètres clés</p>', unsafe_allow_html=True)

        # Tableau synthèse
        season = get_season(month)
        season_emoji = {'Summer': '☀️', 'Autumn': '🍂', 'Winter': '❄️', 'Spring': '🌸'}

        data_summary = {
            "Variable": [
                "📍 Localisation", "📅 Saison", "🌡️ Temp. Min/Max",
                "💧 Humidité 15h", "🌧️ Pluie aujourd'hui", "💨 Rafale max",
                "🔵 Pression 9h→15h", "☁️ Couverture nuageuse", "☀️ Ensoleillement"
            ],
            "Valeur": [
                f"{location}",
                f"{season_emoji.get(season,'')} {season}",
                f"{min_temp}°C / {max_temp}°C",
                f"{humidity_3pm}%",
                rain_today,
                f"{wind_gust_speed} km/h ({wind_gust_dir})",
                f"{pressure_9am} → {pressure_3pm} hPa",
                f"{cloud_3pm}/8 octants",
                f"{sunshine}h"
            ],
            "Impact": [
                "Neutre", "Modéré", "Modéré",
                "⚠️ Fort" if humidity_3pm > 70 else "Faible",
                "⚠️ Fort" if rain_today == 'Oui' else "Faible",
                "⚠️ Fort" if wind_gust_speed > 60 else "Modéré",
                "⚠️ Fort" if abs(pressure_9am - pressure_3pm) > 2 else "Faible",
                "Modéré",
                "Modéré"
            ]
        }
        df_summary = pd.DataFrame(data_summary)

        # Affichage stylisé
        for _, row in df_summary.iterrows():
            color = "#e8455a" if "⚠️" in str(row["Impact"]) else "#8fa8cc"
            st.markdown(f"""
            <div style="display:flex; justify-content:space-between; align-items:center;
                        padding: 0.55rem 0.8rem; border-bottom: 1px solid rgba(100,150,220,0.1);
                        font-size:0.9rem;">
                <span style="color:#c8d8f0">{row['Variable']}</span>
                <span style="color:#f0f4ff; font-weight:500">{row['Valeur']}</span>
                <span style="color:{color}; font-size:0.8rem">{row['Impact']}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Indicateurs features dérivées
        st.markdown('<p class="section-title">Features dérivées calculées</p>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Amplitude thermique", f"{max_temp - min_temp:.1f}°C")
        with c2:
            st.metric("Chute de pression", f"{pressure_9am - pressure_3pm:.1f} hPa",
                      delta=f"{'⬆' if pressure_9am > pressure_3pm else '⬇'} tendance")
        with c3:
            st.metric("Variation humidité", f"{humidity_9am - humidity_3pm:+.0f}%")


# ══════════════════════════════════════════════
# TAB 2 — SCÉNARIOS WHAT-IF
# ══════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">Exploration de scénarios hypothétiques</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Ajustez les paramètres ci-dessous pour explorer comment la probabilité de pluie évolue
    dans différents scénarios, en gardant tous les autres paramètres fixes.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Scénario 1 : Température
    with st.expander("🌡️ Scénario 1 — Impact de la température", expanded=True):
        col_s1, col_chart1 = st.columns([1, 2])
        with col_s1:
            st.markdown("**Faire varier la température maximale** en gardant tous les autres paramètres constants.")
            temp_range_vals = np.arange(-5, 50.1, 2.5)

        with col_chart1:
            probas_temp = []
            for t in temp_range_vals:
                p = base_params.copy()
                p['max_temp'] = t
                p['temp_3pm'] = t - 3
                probas_temp.append(predict(p) * 100)

            fig_temp = go.Figure()
            fig_temp.add_trace(go.Scatter(
                x=temp_range_vals, y=probas_temp,
                mode='lines+markers',
                line=dict(color='#e8455a', width=2.5),
                marker=dict(size=6, color='#e8455a'),
                fill='tozeroy', fillcolor='rgba(232,69,90,0.1)',
                name='Probabilité pluie'
            ))
            fig_temp.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                               annotation_text="Seuil 50%", annotation_font_color="#f5c842")
            fig_temp.add_vline(x=max_temp, line_dash="dot", line_color="#74b3ff",
                               annotation_text=f"Actuel: {max_temp}°C",
                               annotation_font_color="#74b3ff")
            fig_temp.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(title='Température maximale (°C)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                yaxis=dict(title='P(Pluie) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig_temp, use_container_width=True, config={'displayModeBar': False})

    # Scénario 2 : Humidité
    with st.expander("💧 Scénario 2 — Impact de l'humidité", expanded=True):
        col_s2, col_chart2 = st.columns([1, 2])
        with col_s2:
            st.markdown("**Faire varier l'humidité à 15h** en gardant tous les autres paramètres constants.")

        with col_chart2:
            humidity_range = np.arange(0, 101, 5)
            probas_hum = []
            for h in humidity_range:
                p = base_params.copy()
                p['humidity_3pm'] = h
                probas_hum.append(predict(p) * 100)

            fig_hum = go.Figure()
            fig_hum.add_trace(go.Scatter(
                x=humidity_range, y=probas_hum,
                mode='lines+markers',
                line=dict(color='#1a6fe0', width=2.5),
                marker=dict(size=6, color='#1a6fe0'),
                fill='tozeroy', fillcolor='rgba(26,111,224,0.12)',
                name='Probabilité pluie'
            ))
            fig_hum.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                              annotation_text="Seuil 50%", annotation_font_color="#f5c842")
            fig_hum.add_vline(x=humidity_3pm, line_dash="dot", line_color="#74b3ff",
                              annotation_text=f"Actuel: {humidity_3pm}%",
                              annotation_font_color="#74b3ff")
            fig_hum.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(title='Humidité à 15h (%)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                yaxis=dict(title='P(Pluie) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig_hum, use_container_width=True, config={'displayModeBar': False})

    # Scénario 3 : Pression
    with st.expander("📉 Scénario 3 — Impact de la chute de pression", expanded=True):
        col_s3, col_chart3 = st.columns([1, 2])
        with col_s3:
            st.markdown("**Faire varier la pression à 15h** (chute = instabilité atmosphérique).")

        with col_chart3:
            pressure_range = np.arange(985, 1040, 1.5)
            probas_press = []
            for pr in pressure_range:
                p = base_params.copy()
                p['pressure_3pm'] = pr
                probas_press.append(predict(p) * 100)

            fig_press = go.Figure()
            fig_press.add_trace(go.Scatter(
                x=pressure_range, y=probas_press,
                mode='lines+markers',
                line=dict(color='#22c55e', width=2.5),
                marker=dict(size=6, color='#22c55e'),
                fill='tozeroy', fillcolor='rgba(34,197,94,0.1)',
                name='Probabilité pluie'
            ))
            fig_press.add_hline(y=50, line_dash="dash", line_color="#f5c842",
                                annotation_text="Seuil 50%", annotation_font_color="#f5c842")
            fig_press.add_vline(x=pressure_3pm, line_dash="dot", line_color="#74b3ff",
                                annotation_text=f"Actuel: {pressure_3pm} hPa",
                                annotation_font_color="#74b3ff")
            fig_press.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(title='Pression atmosphérique à 15h (hPa)', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'),
                yaxis=dict(title='P(Pluie) %', color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)', range=[0, 100]),
                showlegend=False, height=280, margin=dict(l=10, r=10, t=20, b=10)
            )
            st.plotly_chart(fig_press, use_container_width=True, config={'displayModeBar': False})

    # Scénario 4 : Comparaison ville par ville
    with st.expander("🗺️ Scénario 4 — Comparaison entre villes", expanded=False):
        st.markdown("**Même journée météo, différentes villes** — impact de la localisation sur la prédiction.")
        
        cities_to_compare = st.multiselect(
            "Choisir les villes à comparer",
            LOCATIONS,
            default=['Sydney', 'Melbourne', 'Darwin', 'Hobart', 'Perth', 'Brisbane', 'Adelaide', 'Canberra']
        )

        if cities_to_compare:
            city_probas = []
            for city in cities_to_compare:
                p = base_params.copy()
                p['location'] = city
                city_probas.append({
                    'Ville': city,
                    'Probabilité (%)': round(predict(p) * 100, 1)
                })

            df_cities = pd.DataFrame(city_probas).sort_values('Probabilité (%)', ascending=True)
            colors_bar = ['#1a6fe0' if v >= 50 else '#f5c842' for v in df_cities['Probabilité (%)']]

            fig_cities = go.Figure(go.Bar(
                x=df_cities['Probabilité (%)'],
                y=df_cities['Ville'],
                orientation='h',
                marker_color=colors_bar,
                text=[f"{v}%" for v in df_cities['Probabilité (%)']],
                textposition='outside',
                textfont=dict(color='#f0f4ff', size=11)
            ))
            fig_cities.add_vline(x=50, line_dash="dash", line_color="#e8455a",
                                 annotation_text="Seuil 50%", annotation_font_color="#e8455a")
            fig_cities.update_layout(
                paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
                xaxis=dict(title='Probabilité de pluie (%)', color='#8fa8cc',
                           gridcolor='rgba(100,150,220,0.1)', range=[0, 105]),
                yaxis=dict(color='#8fa8cc'),
                height=max(300, len(cities_to_compare) * 38),
                margin=dict(l=10, r=60, t=20, b=10),
                showlegend=False
            )
            st.plotly_chart(fig_cities, use_container_width=True, config={'displayModeBar': False})


# ══════════════════════════════════════════════
# TAB 3 — SENSIBILITÉ
# ══════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">Analyse de sensibilité globale</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
    Cette analyse mesure l'impact de chaque variable sur la probabilité de pluie,
    en faisant varier chacune de ±30% autour de sa valeur actuelle.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    with st.spinner("Calcul de la sensibilité en cours..."):
        sensitivity_vars = {
            'Humidité 15h': ('humidity_3pm', 0, 100, humidity_3pm),
            'Pression 15h': ('pressure_3pm', 985, 1040, pressure_3pm),
            'Humidité 9h': ('humidity_9am', 0, 100, humidity_9am),
            'Rafale max': ('wind_gust_speed', 0, 150, wind_gust_speed),
            'Temp. Max': ('max_temp', -5, 50, max_temp),
            'Temp. Min': ('min_temp', -10, 35, min_temp),
            'Sunshine': ('sunshine', 0, 14, sunshine),
            'Pluie (mm)': ('rainfall', 0, 100, rainfall),
            'Nuages 15h': ('cloud_3pm', 0, 8, cloud_3pm),
            'Pression 9h': ('pressure_9am', 985, 1040, pressure_9am),
        }

        sensitivity_results = []
        for label, (key, vmin, vmax, vcur) in sensitivity_vars.items():
            val_low = max(vmin, vcur * 0.7 if vcur > 0 else vmin)
            val_high = min(vmax, vcur * 1.3 + 5)

            p_low = base_params.copy(); p_low[key] = val_low
            p_high = base_params.copy(); p_high[key] = val_high

            delta = (predict(p_high) - predict(p_low)) * 100
            sensitivity_results.append({'Variable': label, 'Impact (pts %)': round(delta, 1)})

        df_sens = pd.DataFrame(sensitivity_results).sort_values('Impact (pts %)', key=abs, ascending=True)

    col_sa, col_sb = st.columns([2, 1])

    with col_sa:
        colors_sens = ['#1a6fe0' if v > 0 else '#e8455a' for v in df_sens['Impact (pts %)']]
        fig_sens = go.Figure(go.Bar(
            x=df_sens['Impact (pts %)'],
            y=df_sens['Variable'],
            orientation='h',
            marker_color=colors_sens,
            text=[f"{v:+.1f} pts" for v in df_sens['Impact (pts %)']],
            textposition='outside',
            textfont=dict(color='#f0f4ff', size=11)
        ))
        fig_sens.add_vline(x=0, line_color='#8fa8cc', line_width=1)
        fig_sens.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
            xaxis=dict(
                title='Variation de P(Pluie) en points % (val. basse → val. haute)',
                color='#8fa8cc', gridcolor='rgba(100,150,220,0.1)'
            ),
            yaxis=dict(color='#8fa8cc'),
            height=420, margin=dict(l=10, r=80, t=20, b=10), showlegend=False
        )
        st.plotly_chart(fig_sens, use_container_width=True, config={'displayModeBar': False})

    with col_sb:
        st.markdown('<p class="section-title">Lecture</p>', unsafe_allow_html=True)
        st.markdown("""
        <div style="font-size:0.88rem; color:#a8c8ff; line-height:1.7;">
        <b style="color:#1a6fe0">■ Bleu</b> — Augmenter cette variable <b>hausse</b> la probabilité de pluie.<br><br>
        <b style="color:#e8455a">■ Rouge</b> — Augmenter cette variable <b>baisse</b> la probabilité de pluie.<br><br>
        La longueur de la barre indique <b>l'intensité de l'effet</b>.<br><br>
        </div>
        """, unsafe_allow_html=True)

        # Top 3 variables
        df_top = df_sens.copy()
        df_top['abs'] = df_top['Impact (pts %)'].abs()
        df_top = df_top.nlargest(3, 'abs')

        st.markdown('<p class="section-title" style="margin-top:1rem;">Top 3 variables</p>', unsafe_allow_html=True)
        for _, row in df_top.iterrows():
            direction = "↑ hausse" if row['Impact (pts %)'] > 0 else "↓ baisse"
            color = "#74b3ff" if row['Impact (pts %)'] > 0 else "#ff8a9a"
            st.markdown(f"""
            <div style="background:rgba(27,45,69,0.7); border:1px solid rgba(100,150,220,0.2);
                        border-radius:10px; padding:0.8rem; margin-bottom:0.5rem;">
                <div style="font-weight:600; color:#f0f4ff; font-size:0.95rem">{row['Variable']}</div>
                <div style="color:{color}; font-size:0.85rem">{direction} la P(Pluie)</div>
                <div style="color:#8fa8cc; font-size:0.8rem">Impact : {row['Impact (pts %)']:+.1f} pts</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Heatmap mensuelle what-if
        st.markdown('<p class="section-title">P(Pluie) selon le mois</p>', unsafe_allow_html=True)
        monthly_probas = []
        months_labels = ['Jan', 'Fév', 'Mar', 'Avr', 'Mai', 'Jun',
                         'Jul', 'Aoû', 'Sep', 'Oct', 'Nov', 'Déc']
        for m in range(1, 13):
            p = base_params.copy()
            p['month'] = m
            monthly_probas.append(predict(p) * 100)

        fig_month = go.Figure(go.Bar(
            x=months_labels, y=monthly_probas,
            marker_color=['#1a6fe0' if v >= 50 else '#74b3ff' for v in monthly_probas],
            text=[f"{v:.0f}%" for v in monthly_probas],
            textposition='outside', textfont=dict(color='#f0f4ff', size=9)
        ))
        fig_month.add_hline(y=50, line_dash="dash", line_color="#f5c842")
        fig_month.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(13,27,42,0.5)',
            xaxis=dict(color='#8fa8cc', tickfont=dict(size=9)),
            yaxis=dict(color='#8fa8cc', range=[0, 105], tickfont=dict(size=9)),
            height=220, margin=dict(l=5, r=5, t=5, b=5), showlegend=False
        )
        st.plotly_chart(fig_month, use_container_width=True, config={'displayModeBar': False})
