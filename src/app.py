"""Démonstration Streamlit : inférence CPU et conformité PPE.

Lancer depuis la racine du projet :

    streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from compliance import assess, draw_compliance
from inference import DEFAULT_CONFIDENCE, infer_image, load_image, load_model

SAMPLES = sorted((ROOT / "data" / "images" / "test").glob("*.jpg"))[:12]


@st.cache_resource
def model():
    return load_model()


def bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def read_upload(uploaded) -> np.ndarray:
    name = Path(uploaded.name)
    if name.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
        raise ValueError("Format non accepté. Utiliser JPG, JPEG ou PNG.")
    data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Image illisible.")
    return image


st.set_page_config(page_title="PPE Detection", layout="wide")
st.title("Detection of Personal Protective Equipment")
st.caption(
    "L'absence de détection ne prouve pas l'absence de l'équipement. "
    "Un statut suspecté signale seulement qu'un casque ou un gilet n'a pas été associé "
    "à une zone qui paraît visible."
)

confidence = st.sidebar.slider("Seuil de confiance", min_value=0.05, max_value=0.95, value=DEFAULT_CONFIDENCE, step=0.05)
st.sidebar.markdown(
    "Association : centre du casque dans les 30 % supérieurs de la personne, "
    "centre du gilet entre 30 % et 75 % de la hauteur. "
    "Un casque dont le centre est plus bas n'est pas compté comme porté."
)
uploaded = st.file_uploader("Image JPG, JPEG ou PNG", type=["jpg", "jpeg", "png"])
sample_labels = ["Aucune"] + [path.name for path in SAMPLES]
sample_name = st.selectbox("Ou une image du split test", sample_labels)

image = None
if uploaded is not None:
    try:
        image = read_upload(uploaded)
    except ValueError as error:
        st.error(str(error))
elif sample_name != "Aucune":
    image = load_image(next(path for path in SAMPLES if path.name == sample_name))

if image is None:
    st.info("Choisir une image pour lancer l'inférence sur CPU.")
    st.stop()

result = infer_image(model(), image, confidence=confidence)
report = assess(result.detections, result.width, result.height)
overlay = draw_compliance(image, result.detections, report)

counts = report.counts
column_image, column_table = st.columns(2)
with column_image:
    st.image(bgr_to_rgb(overlay), caption="Personnes colorées selon le statut. Équipement gris : détecté mais non porté.")
with column_table:
    st.metric("Temps de traitement", f"{result.elapsed_s * 1000:.0f} ms")
    st.write(
        f"Personnes : {len(report.persons)} · "
        f"Conformes : {counts['CONFORME']} · "
        f"Suspectées : {counts['NON CONFORME — SUSPECTÉ']} · "
        f"Indéterminées : {counts['INDÉTERMINÉ']}"
    )
    if not report.persons:
        st.warning("Aucune personne détectée. Cela ne signifie pas qu'il n'y a personne sur l'image.")
    else:
        st.dataframe(
            [
                {
                    "personne": index + 1,
                    "statut": person.status,
                    "casque": person.helmet,
                    "gilet": person.vest,
                    "raison": person.reason,
                }
                for index, person in enumerate(report.persons)
            ],
            hide_index=True,
            width="stretch",
        )
