"""
Modules 1 & 6 - Image upload + result display (Streamlit UI).

Run:
    streamlit run app.py
"""
import os
import sys

import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from calorie_estimator import CalorieEstimator  # noqa: E402
from config import MODEL_PATH, REPORTS_DIR  # noqa: E402
from preprocessing import load_image  # noqa: E402

st.set_page_config(page_title="Food Calorie Predictor", page_icon="🍽️", layout="wide")


@st.cache_resource(show_spinner="Loading the trained CNN model ...")
def get_classifier():
    from predict import FoodClassifier
    return FoodClassifier()


@st.cache_resource
def get_estimator():
    return CalorieEstimator()


st.title("🍽️ Food Image Calorie & Category Prediction")
st.caption("CNN (EfficientNetB0 transfer learning) + fully-connected ANN head → food category → "
           "nutrition-database calorie estimate")

if not os.path.exists(MODEL_PATH):
    st.error("No trained model found. Run `python src/download_dataset.py` and "
             "`python src/train.py` first.")
    st.stop()

clf, est = get_classifier(), get_estimator()
if "log" not in st.session_state:
    st.session_state.log = []

with st.sidebar:
    st.header("About the model")
    st.write(f"**Classes:** {len(clf.class_names)}")
    st.write(", ".join(est.info(c)["display_name"] for c in clf.class_names))
    mpath = os.path.join(REPORTS_DIR, "metrics.json")
    if os.path.exists(mpath):
        m = pd.read_json(mpath, typ="series")
        st.metric("Test accuracy", f"{m['accuracy']:.1%}")
        st.metric("Macro F1-score", f"{m['macro_f1']:.3f}")
    threshold = st.slider("Low-confidence warning below", 0.0, 1.0, 0.5, 0.05)

uploaded = st.file_uploader("Upload a food photo (JPG, JPEG or PNG)", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    try:
        img = load_image(uploaded)
    except Exception:
        st.error("That file could not be read as an image.")
        st.stop()

    col_img, col_res = st.columns([1, 1.2], gap="large")
    with col_img:
        st.image(img, caption="Uploaded image", use_container_width=True)

    with col_res:
        with st.spinner("Classifying ..."):
            res = clf.analyse(img, top_k=5)
        preds = res["top"]
        food, conf = preds[0]

        manual = None
        if not res["is_food"]:
            st.error("🚫 Not recognised as one of the 20 foods this model knows "
                     f"({res['reason']}). Please upload a clear photo of a single food item. "
                     "No category or calories are shown, because they would be a guess.")
            with st.expander("I am sure it is food - choose the category myself"):
                manual = st.selectbox("Food category", clf.class_names, index=None, placeholder="Select a food ...",
                                      format_func=lambda c: est.info(c)["display_name"])
            if manual is None:
                st.caption("Closest (unreliable) model guesses: "
                           + ", ".join(f"{est.info(c)['display_name']} {p:.0%}" for c, p in preds[:3]))
                st.stop()
            food, conf = manual, 0.0   # user-chosen label: confidence is not applicable

        # let the user correct a wrong prediction (future-enhancement #5)
        options = clf.class_names
        chosen = st.selectbox("Food category (you can correct it)", options,
                              index=options.index(food),
                              format_func=lambda c: est.info(c)["display_name"])
        info = est.info(chosen)
        mode = st.radio("Portion", ["Servings", "Grams"], horizontal=True)
        if mode == "Servings":
            servings = st.number_input(f"Number of servings ({info['serving_desc']} ≈ {info['serving_g']:g} g)",
                                       0.25, 10.0, 1.0, 0.25)
            n = est.estimate(chosen, servings=servings)
        else:
            grams = st.number_input("Weight (g)", 10.0, 2000.0, float(info["serving_g"]), 10.0)
            n = est.estimate(chosen, grams=grams)

        st.metric("Predicted category", est.info(food)["display_name"])
        c2, c3 = st.columns(2)
        c2.metric("Confidence", f"{conf:.1%}" if manual is None else "user-selected")
        c3.metric("Estimated calories", f"{n.calories:.0f} kcal")
        if manual is None and conf < threshold:
            st.warning("Low confidence - the image may be unclear or the food may not be one of "
                       "the trained categories. Please check the category above.")

        st.markdown(f"**Nutrition for ~{n.grams:g} g** ({n.servings:g} × {n.serving_desc})")
        st.dataframe(pd.DataFrame({"Nutrient": ["Calories", "Protein", "Carbohydrates", "Fat"],
                                   "Amount": [f"{n.calories:.0f} kcal", f"{n.protein_g} g",
                                              f"{n.carbs_g} g", f"{n.fat_g} g"]}),
                     hide_index=True, use_container_width=True)

        st.markdown("**Top-5 predictions**")
        st.bar_chart(pd.DataFrame({"probability": [p for _, p in preds]},
                                  index=[est.info(c)["display_name"] for c, _ in preds]),
                     horizontal=True)

        if st.button("➕ Add to today's meal log"):
            st.session_state.log.append({"Food": n.display_name, "Grams": n.grams, "kcal": n.calories,
                                         "Protein g": n.protein_g, "Carbs g": n.carbs_g, "Fat g": n.fat_g})

    st.info("Calories are a **database-based estimate** for the predicted category and the portion you "
            "selected. The CNN does not measure calories; oil, sugar, recipe and portion size change "
            "the real value.")

if st.session_state.log:
    st.subheader("Today's meal log")
    log = pd.DataFrame(st.session_state.log)
    st.dataframe(log, hide_index=True, use_container_width=True)
    st.metric("Total", f"{log['kcal'].sum():.0f} kcal")
    if st.button("Clear log"):
        st.session_state.log = []
        st.rerun()

with st.expander("Model evaluation (test set)"):
    for f, cap in [("training_curves.png", "Training curves"), ("confusion_matrix.png", "Confusion matrix")]:
        p = os.path.join(REPORTS_DIR, f)
        if os.path.exists(p):
            st.image(p, caption=cap)
    rp = os.path.join(REPORTS_DIR, "classification_report.txt")
    if os.path.exists(rp):
        st.code(open(rp).read())
