
from pathlib import Path
import sys
import re

import streamlit as st
import pandas as pd
import numpy as np
import joblib

ROOT_DIR = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT_DIR / "src"))

from maintenance_alerts import get_maintenance_alert

DATA_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
DOCS_DIR = ROOT_DIR / "docs"
FIGURES_DIR = DOCS_DIR / "figures"

st.set_page_config(
    page_title="PredictMaintAI",
    page_icon="⚙️",
    layout="wide"
)

MODELS = {
    "Baseline": "baseline.joblib",
    "RF initial": "random_forest.joblib",
    "RF optimise": "random_forest_optimized.joblib"
}


@st.cache_data
def load_data():

    test = pd.read_csv(
        DATA_DIR / "test_scaled.csv"
    )

    predictions = pd.read_csv(
        DATA_DIR / "final_test_predictions.csv"
    )

    metrics = pd.read_csv(
        DOCS_DIR / "final_models_comparison.csv"
    )

    return test, predictions, metrics


@st.cache_resource
def load_model(model_name):

    return joblib.load(
        MODELS_DIR / MODELS[model_name]
    )


def main():

    st.title("⚙️ PredictMaintAI")

    st.subheader(
        "Maintenance predictive intelligente"
    )

    st.caption(
        "PFA B11 - EMSI | Imane Mtal et Safae Assal"
    )

    try:
        test, predictions, metrics = load_data()

    except FileNotFoundError as error:
        st.error(f"Fichier manquant : {error}")
        st.stop()

    # Barre laterale

    st.sidebar.title("Configuration")

    engine_id = st.sidebar.selectbox(
        "Selectionner un moteur",
        sorted(test["engine_id"].unique())
    )

    model_name = st.sidebar.selectbox(
        "Selectionner un modele",
        list(MODELS.keys())
    )

    st.sidebar.info(
        "La baseline est proposee par defaut "
        "selon son NASA Score en validation."
    )

    st.sidebar.markdown("### Projet PFA B11")

    st.sidebar.write("Data : Imane Mtal")
    st.sidebar.write("Machine Learning : Safae Assal")
    st.sidebar.write("Dataset : NASA C-MAPSS FD001")

    # Donnees du moteur selectionne

    engine = test[
        test["engine_id"] == engine_id
    ].sort_values("cycle").copy()

    final_row = predictions[
        predictions["engine_id"] == engine_id
    ].iloc[0]

    try:
        model = load_model(model_name)

    except FileNotFoundError as error:
        st.error(f"Modele manquant : {error}")
        st.stop()

    features = list(model.feature_names_in_)

    # Prediction du dernier cycle observe

    last_cycle = engine.tail(1)

    rul_predicted = float(
        np.maximum(
            model.predict(last_cycle[features]),
            0
        )[0]
    )

    rul_real = float(final_row["RUL_real"])

    absolute_error = abs(
        rul_predicted - rul_real
    )

    status, recommendation = get_maintenance_alert(
        rul_predicted
    )

    # Indicateurs principaux

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Moteurs disponibles",
        test["engine_id"].nunique()
    )

    col2.metric(
        "Configurations ML",
        len(MODELS)
    )

    col3.metric(
        "Variables du modele",
        len(features)
    )

    st.divider()

    st.header(f"Analyse du moteur {engine_id}")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Dernier cycle",
        int(last_cycle["cycle"].iloc[0])
    )

    col2.metric(
        "RUL predite",
        f"{rul_predicted:.2f} cycles"
    )

    col3.metric(
        "RUL reelle",
        f"{rul_real:.0f} cycles"
    )

    col4.metric(
        "Erreur absolue",
        f"{absolute_error:.2f} cycles"
    )

    st.caption(
        "La RUL reelle est connue uniquement "
        "pour l'evaluation du dataset de test."
    )

    # Systeme d'alertes

    st.subheader("Alerte de maintenance")

    if status == "CRITIQUE":

        st.error(
            f"CRITIQUE - {recommendation}"
        )

    elif status == "ATTENTION":

        st.warning(
            f"ATTENTION - {recommendation}"
        )

    else:

        st.success(
            f"NORMAL - {recommendation}"
        )

    st.caption(
        "Alerte indicative du prototype. "
        "Ne remplace pas une inspection technique."
    )

    # Onglets

    tab1, tab2, tab3, tab4 = st.tabs([
        "Prediction RUL",
        "Capteurs",
        "Performances ML",
        "Rapport final"
    ])

    # ONGLET 1 : PREDICTION RUL

    with tab1:

        st.subheader(
            "Evolution de la RUL predite"
        )

        history = engine[
            engine["cycle"] >= 30
        ].copy()

        if history.empty:
            history = engine.tail(1).copy()

            st.info(
                "Historique court : seul le dernier "
                "cycle est presente."
            )

        history["RUL_predite"] = np.maximum(
            model.predict(history[features]),
            0
        )

        st.line_chart(
            history.set_index("cycle")[
                ["RUL_predite"]
            ]
        )

        st.caption(
            "Predictions historiques du modele "
            "a partir des cycles disponibles."
        )

        st.subheader(
            "Comparaison au dernier cycle"
        )

        comparison = pd.DataFrame({
            "Type": [
                "RUL reelle",
                "Baseline",
                "RF initial",
                "RF optimise"
            ],
            "RUL": [
                rul_real,
                final_row["Baseline"],
                final_row["RF_initial"],
                final_row["RF_optimise"]
            ]
        })

        st.bar_chart(
            comparison.set_index("Type")
        )

        st.dataframe(
            comparison,
            hide_index=True
        )

    # ONGLET 2 : CAPTEURS

    with tab2:

        st.subheader(
            "Evolution des capteurs"
        )

        sensors = [
            col for col in engine.columns
            if re.fullmatch(r"sensor_\d+", col)
        ]

        if sensors:

            selected_sensor = st.selectbox(
                "Choisir un capteur",
                sensors
            )

            st.line_chart(
                engine.set_index("cycle")[
                    [selected_sensor]
                ]
            )

            st.caption(
                "Les valeurs des capteurs sont "
                "standardisees."
            )

        else:

            st.info(
                "Aucun capteur brut standardise "
                "disponible."
            )

        st.subheader(
            "Dernieres observations"
        )

        st.dataframe(
            engine.tail(10),
            hide_index=True
        )

    # ONGLET 3 : PERFORMANCES ML

    with tab3:

        st.subheader(
            "Evaluation sur 100 moteurs"
        )

        st.dataframe(
            metrics.round(4),
            hide_index=True
        )

        # Correction : barres MAE et RMSE cote a cote

        st.bar_chart(
            metrics.set_index("Model")[
                ["MAE", "RMSE"]
            ],
            stack=False
        )

        best_rmse = metrics.loc[
            metrics["RMSE"].idxmin()
        ]

        best_nasa = metrics.loc[
            metrics["NASA_Score"].idxmin()
        ]

        col1, col2 = st.columns(2)

        col1.metric(
            "Meilleur RMSE",
            f"{best_rmse['RMSE']:.2f}",
            best_rmse["Model"],
            delta_color="off"
        )

        col2.metric(
            "Meilleur NASA Score",
            f"{best_nasa['NASA_Score']:.2f}",
            best_nasa["Model"],
            delta_color="off"
        )

        st.info(
            "Le Random Forest optimise obtient "
            "le meilleur RMSE. La baseline "
            "obtient le meilleur NASA Score."
        )

    # ONGLET 4 : RAPPORT FINAL

    with tab4:

        st.subheader(
            "Graphiques de l'evaluation finale"
        )

        figures = [
            "final_errors_comparison.png",
            "final_nasa_comparison.png",
            "final_rul_predictions.png",
            "final_errors_distribution.png",
            "final_real_vs_predicted.png"
        ]

        for figure in figures:

            path = FIGURES_DIR / figure

            if path.exists():
                st.image(str(path))

        st.download_button(
            label="Telecharger les predictions",
            data=predictions.to_csv(index=False),
            file_name="final_test_predictions.csv",
            mime="text/csv"
        )

        st.download_button(
            label="Telecharger les metriques",
            data=metrics.to_csv(index=False),
            file_name="final_models_comparison.csv",
            mime="text/csv"
        )

    st.divider()

    st.caption(
        "PredictMaintAI - EMSI - PFA B11 - "
        "Imane Mtal et Safae Assal"
    )


if __name__ == "__main__":
    main()
