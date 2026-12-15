"""Web interface (Streamlit) on top of the tag API: it only calls the API, it never loads a model itself.

    python run.py                             # API + interface together
    streamlit run src/ui.py                   # interface only (the API must already run)

The API address comes from the API_URL environment variable (default http://127.0.0.1:8000).
"""
import html
import os

import altair as alt
import httpx
import pandas as pd
import streamlit as st

API_URL = os.environ.get("API_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 120  # a large file on CPU takes a while
MODEL_LABELS = {"transformer": "Transformer (MPNet fine-tuné)", "tfidf": "TF-IDF + régression logistique"}
MODEL_SHORT = {"transformer": "Transformer", "tfidf": "TF-IDF"}
EXAMPLES = [
    "How to merge two dictionaries in Python?",
    "jQuery click event not firing on dynamically added elements",
    "How do I join two tables in SQL Server?",
    "UITableView reload data not working on iPhone",
]
ACCENT = "#2563EB"

CSS = f"""
<style>
.block-container {{padding-top: 2rem; max-width: 1150px;}}
.hero {{background: linear-gradient(135deg, #1E3A8A 0%, {ACCENT} 100%); color: white;
        padding: 1.6rem 2rem; border-radius: 16px; margin-bottom: 1.4rem;}}
.hero h1 {{color: white; font-size: 2rem; margin: 0 0 .3rem 0; padding: 0;}}
.hero p {{color: #DBEAFE; margin: 0; font-size: 1.02rem;}}
.chips {{display: flex; flex-wrap: wrap; gap: .5rem; margin: .4rem 0 1rem 0;}}
.chip {{background: #EFF6FF; color: #1E40AF; border: 1px solid #BFDBFE; border-radius: 999px;
        padding: .3rem .85rem; font-weight: 600; font-family: ui-monospace, monospace; font-size: .95rem;}}
.chip.top {{background: {ACCENT}; color: white; border-color: {ACCENT};}}
.muted {{color: #64748B; font-size: .9rem;}}
.status {{display: inline-flex; align-items: center; gap: .45rem; font-size: .9rem; color: #166534;}}
.status::before {{content: ""; width: .6rem; height: .6rem; border-radius: 50%; background: #22C55E;}}
</style>
"""


def call(method: str, path: str, **kwargs) -> dict:
    """Call the API; raise RuntimeError with a readable message on failure."""
    try:
        response = httpx.request(method, f"{API_URL}{path}", timeout=TIMEOUT, **kwargs)
    except httpx.HTTPError:
        raise RuntimeError(f"L'API ne répond pas à {API_URL}. Est-elle lancée ? (`python run.py`)")
    if response.status_code != 200:
        is_json = "json" in response.headers.get("content-type", "")
        detail = response.json().get("detail", response.text) if is_json else response.text
        raise RuntimeError(f"Erreur {response.status_code} : {detail}")
    return response.json()


def chips(tags: list[str]) -> str:
    return '<div class="chips notranslate" translate="no">' + "".join(
        f'<span class="chip{" top" if i == 0 else ""}">{html.escape(t)}</span>' for i, t in enumerate(tags)
    ) + "</div>"


def score_chart(top_k: list[dict], threshold: float) -> alt.LayerChart:
    data = pd.DataFrame(top_k)
    data["suggéré"] = data["score"] >= threshold
    data.loc[0, "suggéré"] = True  # the top-1 tag is always suggested
    bars = alt.Chart(data).mark_bar(cornerRadiusEnd=4, height=18).encode(
        x=alt.X("score:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", title=None, grid=False, values=[0, .25, .5, .75, 1])),
        y=alt.Y("tag:N", sort=None, title=None, axis=alt.Axis(labelFontSize=13, labelFont="monospace")),
        color=alt.condition("datum['suggéré']", alt.value(ACCENT), alt.value("#CBD5E1")),
        tooltip=[alt.Tooltip("tag:N"), alt.Tooltip("score:Q", format=".1%")],
    )
    labels = bars.mark_text(align="left", dx=4, fontSize=12, color="#334155").encode(
        text=alt.Text("score:Q", format=".0%"))
    rule = alt.Chart(pd.DataFrame({"seuil": [threshold]})).mark_rule(strokeDash=[4, 4], color="#94A3B8").encode(
        x="seuil:Q", tooltip=[alt.Tooltip("seuil:Q", format=".0%", title="seuil de décision")])
    return (bars + labels + rule).properties(height=36 * len(data) + 10).configure_view(stroke=None)


def show_prediction(result: dict, threshold: float) -> None:
    st.markdown("**Tags suggérés**")
    st.markdown(chips(result["tags"]), unsafe_allow_html=True)
    st.markdown(f'<span class="muted">Scores des {len(result["top_k"])} meilleurs tags — '
                f'au-dessus du seuil ({threshold:.0%}) le tag est suggéré.</span>', unsafe_allow_html=True)
    st.altair_chart(score_chart(result["top_k"], threshold), width="stretch")


def use_example(text: str) -> None:
    st.session_state["title"] = text
    st.session_state["run"] = True


st.set_page_config(page_title="Tags StackOverflow", page_icon="🏷️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🏷️ Suggestion de tags StackOverflow</h1>'
            "<p>Écrivez le titre d'une question : le modèle propose les tags les plus probables "
            "parmi les 50 plus fréquents.</p></div>", unsafe_allow_html=True)

# --- Sidebar: API status and settings
with st.sidebar:
    st.markdown("### ⚙️ Réglages")
    try:
        health = call("GET", "/health")
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    models = health["models"]
    if not models:
        st.error("L'API ne sert aucun modèle : lancez `python src/train.py`.")
        st.stop()
    st.markdown('<span class="status">API connectée</span>', unsafe_allow_html=True)
    options = sorted(models, key=lambda m: m != "transformer")  # same default as the API
    model = st.radio("Modèle", options, format_func=lambda m: MODEL_LABELS.get(m, m))
    k = st.slider("Nombre de tags affichés", 1, 10, 5)
    metrics = models[model].get("metrics", {})
    if "test_precision@1" in metrics:
        st.metric("Tag n°1 correct (jeu de test)", f"{metrics['test_precision@1']:.0%}",
                  help="precision@1 : part des questions du jeu de test dont le tag classé n°1 est un vrai tag.")
    st.caption(f"API : {API_URL}")

single, batch, about = st.tabs(["✏️ Une question", "📄 Un fichier de questions", "ℹ️ Les modèles"])

# --- One question
with single:
    st.text_input("Titre de la question", key="title", placeholder=EXAMPLES[0])
    cols = st.columns([1.3, 1.3, 4])
    run = cols[0].button("Suggérer des tags", type="primary", width="stretch")
    compare = cols[1].toggle("Comparer les 2 modèles", key="compare", disabled=len(models) < 2)
    st.markdown('<span class="muted">Exemples :</span>', unsafe_allow_html=True)
    example_cols = st.columns(len(EXAMPLES))
    for col, example in zip(example_cols, EXAMPLES):
        col.button(example, on_click=use_example, args=(example,), width="stretch")

    if run or st.session_state.pop("run", False):
        title = st.session_state.get("title", "").strip()
        if not title:
            st.warning("Écrivez un titre de question.")
        else:
            shown = options if compare else [model]
            columns = st.columns(len(shown), gap="large")
            for col, name in zip(columns, shown):
                with col:
                    if compare:
                        st.markdown(f"#### {MODEL_SHORT.get(name, name)}")
                    try:
                        result = call("POST", "/predict", json={"title": title}, params={"model": name, "k": k})
                    except RuntimeError as e:
                        st.error(str(e))
                    else:
                        show_prediction(result, models[name]["threshold"])

# --- A file of questions
with batch:
    st.markdown("Déposez un fichier **.csv** avec une colonne `title`, ou un **.txt** avec un titre par ligne.")
    uploaded = st.file_uploader("Fichier", type=["csv", "txt"], label_visibility="collapsed")
    if uploaded is not None and st.button("Analyser le fichier", type="primary"):
        try:
            with st.spinner("Prédiction en cours…"):
                result = call("POST", "/predict/batch", params={"model": model, "k": k},
                              files={"file": (uploaded.name, uploaded.getvalue())})
        except RuntimeError as e:
            st.error(str(e))
        else:
            predictions = result["predictions"]
            rows = pd.DataFrame({
                "titre": [p["title"] for p in predictions],
                "tags suggérés": [", ".join(p["tags"]) for p in predictions],
                "tag n°1": [p["top_k"][0]["tag"] for p in predictions],
                "confiance": [p["top_k"][0]["score"] for p in predictions],
            })
            c1, c2, c3 = st.columns(3)
            c1.metric("Questions analysées", result["count"])
            c2.metric("Tags différents proposés", rows["tag n°1"].nunique())
            c3.metric("Confiance moyenne (tag n°1)", f"{rows['confiance'].mean():.0%}")

            left, right = st.columns([2, 1], gap="large")
            with left:
                st.dataframe(rows, hide_index=True, width="stretch", column_config={
                    "confiance": st.column_config.ProgressColumn("confiance", min_value=0.0, max_value=1.0,
                                                                 format="percent"),
                })
                st.download_button("⬇️ Télécharger les résultats (CSV)", rows.to_csv(index=False).encode("utf-8"),
                                   file_name="tags_suggeres.csv", mime="text/csv")
            with right:
                counts = rows["tag n°1"].value_counts().head(10).rename_axis("tag").reset_index(name="questions")
                st.markdown("**Tags n°1 les plus fréquents**")
                st.altair_chart(alt.Chart(counts).mark_bar(color=ACCENT, cornerRadiusEnd=4).encode(
                    x=alt.X("questions:Q", title=None, axis=alt.Axis(tickMinStep=1)),
                    y=alt.Y("tag:N", sort="-x", title=None),
                    tooltip=["tag", "questions"],
                ).properties(height=30 * len(counts) + 10), width="stretch")

# --- About the models
with about:
    st.markdown(
        "Deux approches, entraînées et évaluées sur les mêmes données (3 847 questions, split 70/15/15) :\n"
        "- **TF-IDF + régression logistique** : le titre devient un vecteur de poids de mots et de morceaux de mots ; "
        "une régression logistique par tag. Rapide et léger.\n"
        "- **Transformer** : `all-mpnet-base-v2`, pré-entraîné à comparer le sens de phrases, ré-entraîné (fine-tuning) "
        "sur nos titres avec une sortie par tag.\n\n"
        "**Critère de succès** fixé avant l'expérimentation : le tag classé n°1 est correct pour au moins 70 % des "
        "questions du jeu de test (*precision@1*).")
    table = pd.DataFrame([
        {"modèle": MODEL_LABELS.get(n, n),
         "precision@1": m["metrics"].get("test_precision@1"),
         "micro-F1": m["metrics"].get("test_micro_f1"),
         "macro-F1": m["metrics"].get("test_macro_f1"),
         "seuil": m["threshold"]}
        for n, m in models.items()])
    st.dataframe(table, hide_index=True, width="stretch", column_config={
        "precision@1": st.column_config.NumberColumn(format="percent"),
        "micro-F1": st.column_config.NumberColumn(format="%.3f"),
        "macro-F1": st.column_config.NumberColumn(format="%.3f"),
        "seuil": st.column_config.NumberColumn(format="%.2f"),
    })
    st.caption("Architecture : cette interface (Streamlit) → API REST (FastAPI) → modèles sauvegardés dans models/.")
