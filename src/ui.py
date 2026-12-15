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
# a large file is slow on a small CPU (free hosting: ~0.6 s per title with the transformer)
TIMEOUT = float(os.environ.get("API_TIMEOUT", "600"))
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
/* tabs */
button[data-baseweb="tab"] p {{font-size: 1.02rem; font-weight: 600;}}
/* large drop zone for the file upload */
[data-testid="stFileUploaderDropzone"] {{min-height: 230px; border: 2px dashed #93C5FD; border-radius: 16px;
        background: #F8FAFF; display: flex; flex-direction: column; justify-content: center; align-items: center;
        gap: 1rem; text-align: center; transition: background .15s, border-color .15s;}}
[data-testid="stFileUploaderDropzone"]:hover {{background: #EFF6FF; border-color: {ACCENT};}}
[data-testid="stFileUploaderDropzoneInstructions"] {{flex-direction: column; align-items: center; gap: .4rem;}}
[data-testid="stFileUploaderDropzoneInstructions"] svg {{width: 3rem; height: 3rem; color: {ACCENT};}}
[data-testid="stFileUploaderDropzoneInstructions"] span {{font-size: 1.1rem; font-weight: 600;}}
/* metric cards */
[data-testid="stMetric"] {{background: white; border: 1px solid #E2E8F0; border-radius: 14px;
        padding: .9rem 1.1rem; box-shadow: 0 1px 2px rgba(15, 23, 42, .04);}}
[data-testid="stMetricValue"] {{color: #1E3A8A;}}
/* model cards */
.cards {{display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; margin: .6rem 0 1rem 0;}}
.card {{border: 1px solid #E2E8F0; border-radius: 16px; padding: 1.2rem 1.4rem; background: white;}}
.card.best {{border: 2px solid {ACCENT}; box-shadow: 0 4px 14px rgba(37, 99, 235, .12);}}
.card h3 {{margin: 0 0 .2rem 0; padding: 0; font-size: 1.15rem;}}
.card .what {{color: #475569; margin: 0 0 .9rem 0; font-size: .95rem;}}
.card .big {{font-size: 2.4rem; font-weight: 700; color: #1E3A8A; line-height: 1;}}
.card .label {{color: #64748B; font-size: .85rem;}}
.badge {{display: inline-block; background: #DCFCE7; color: #166534; border-radius: 999px; padding: .1rem .6rem;
        font-size: .8rem; font-weight: 600; margin-left: .4rem; vertical-align: middle;}}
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
    st.markdown(f'<span class="muted">Version {html.escape(result["version"])} · scores des {len(result["top_k"])} '
                f'meilleurs tags — au-dessus du seuil ({threshold:.0%}) le tag est suggéré.</span>',
                unsafe_allow_html=True)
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
    models = health["models"]  # name -> {"production": version, "versions": {version: {metrics, threshold, ...}}}
    if not models:
        st.error("L'API ne sert aucun modèle : lancez `python src/train.py`.")
        st.stop()
    st.markdown('<span class="status">API connectée</span>', unsafe_allow_html=True)
    options = sorted(models, key=lambda m: m != "transformer")  # same default as the API
    model = st.radio("Modèle", options, format_func=lambda m: MODEL_LABELS.get(m, m))

    production = models[model]["production"]
    versions = list(models[model]["versions"])[::-1]  # newest first

    def version_label(v: str) -> str:
        p1 = models[model]["versions"][v]["metrics"].get("test_precision@1")
        score = "" if p1 is None else f" · {p1:.0%}"
        return f"{v} — production{score}" if v == production else f"{v}{score}"

    version = st.selectbox("Version", versions, index=versions.index(production), format_func=version_label,
                           key=f"version_{model}", help="La production est la meilleure version sur la validation. "
                                                        "Les autres restent disponibles pour comparer.")
    if version != production:
        st.info(f"Version de test : la production reste **{production}**.", icon="🧪")
    k = st.slider("Nombre de tags affichés", 1, 10, 5)
    metrics = models[model]["versions"][version]["metrics"]
    if "test_precision@1" in metrics:
        st.metric(f"Tag n°1 correct (test, {version})", f"{metrics['test_precision@1']:.0%}",
                  help="precision@1 : part des questions du jeu de test dont le tag classé n°1 est un vrai tag.")
    st.caption(f"API : {API_URL}")


def chosen_version(name: str) -> str:
    """The version picked in the sidebar for the selected model, production for the other one."""
    return version if name == model else models[name]["production"]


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
                        st.markdown(f"#### {MODEL_SHORT.get(name, name)} · {chosen_version(name)}")
                    try:
                        result = call("POST", "/predict", json={"title": title},
                                      params={"model": name, "version": chosen_version(name), "k": k})
                    except RuntimeError as e:
                        st.error(str(e))
                    else:
                        show_prediction(result, models[name]["versions"][result["version"]]["threshold"])

# --- A file of questions
with batch:
    st.markdown("Déposez un fichier **.csv** avec une colonne `title`, ou un **.txt** avec un titre par ligne.")
    st.caption("Gros fichier : TF-IDF est bien plus rapide que le transformer (en ligne, 300 titres en ~1 s "
               "contre ~3 min). Choisissez le modèle dans la barre latérale.")
    uploaded = st.file_uploader("Fichier", type=["csv", "txt"], label_visibility="collapsed")
    if uploaded is not None and st.button("Analyser le fichier", type="primary", width="stretch"):
        try:
            with st.spinner("Prédiction en cours…"):
                result = call("POST", "/predict/batch", params={"model": model, "version": version, "k": k},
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
            c1.metric(f"Questions analysées ({MODEL_SHORT.get(model, model)} {result['version']})", result["count"])
            c2.metric("Tags différents proposés", rows["tag n°1"].nunique())
            c3.metric("Confiance moyenne (tag n°1)", f"{rows['confiance'].mean():.0%}")

            st.dataframe(rows, hide_index=True, width="stretch", column_config={
                "titre": st.column_config.TextColumn("titre", width="large"),
                "confiance": st.column_config.ProgressColumn("confiance", min_value=0.0, max_value=1.0,
                                                             format="percent"),
            })
            left, right = st.columns([2, 1], gap="large", vertical_alignment="center")
            with left:
                counts = rows["tag n°1"].value_counts().head(10).rename_axis("tag").reset_index(name="questions")
                st.markdown("**Tags n°1 les plus fréquents**")
                st.altair_chart(alt.Chart(counts).mark_bar(color=ACCENT, cornerRadiusEnd=4).encode(
                    x=alt.X("questions:Q", title=None, axis=alt.Axis(tickMinStep=1, format="d")),
                    y=alt.Y("tag:N", sort="-x", title=None, axis=alt.Axis(labelFont="monospace")),
                    tooltip=["tag", "questions"],
                ).properties(height=30 * len(counts) + 10), width="stretch")
            with right:
                st.download_button("⬇️ Télécharger les résultats (CSV)", rows.to_csv(index=False).encode("utf-8"),
                                   file_name="tags_suggeres.csv", mime="text/csv", type="primary", width="stretch")

# --- About the models
with about:
    summaries = {"transformer": "MPNet pré-entraîné, ré-entraîné sur nos titres, compressé pour la production.",
                 "tfidf": "Mots-clés pondérés + une régression par tag."}
    prod = {n: models[n]["versions"][models[n]["production"]] for n in options}
    p1s = {n: prod[n]["metrics"].get("test_precision@1") for n in options}
    best = max(p1s, key=lambda n: p1s[n] or 0)
    cards = []
    for name in options:
        p1, f1 = p1s[name], prod[name]["metrics"].get("test_micro_f1")
        badge = '<span class="badge">objectif atteint</span>' if p1 and p1 >= 0.70 else ""
        cards.append(
            f'<div class="card{" best" if name == best else ""}">'
            f'<h3>{html.escape(MODEL_LABELS.get(name, name))}{badge}</h3>'
            f'<p class="what">{summaries.get(name, "")}</p>'
            f'<div class="big">{"—" if p1 is None else f"{p1:.0%}"}</div><div class="label">tag n°1 correct (test)</div>'
            + (f'<div class="label" style="margin-top:.5rem">micro-F1 : {f1:.2f}</div>' if f1 is not None else "")
            + f'<div class="label">en production : {html.escape(models[name]["production"])}</div>'
            + "</div>")
    st.markdown('<div class="cards">' + "".join(cards) + "</div>", unsafe_allow_html=True)
    st.caption("Objectif : tag n°1 correct pour ≥ 70 % des questions de test · 3 847 questions, 50 tags.")

    st.markdown("#### Versions")
    history = pd.DataFrame([
        {"modèle": MODEL_SHORT.get(name, name), "version": v,
         "statut": "✅ production" if v == models[name]["production"] else "",
         "description": meta.get("description", ""), "créée le": meta.get("created"),
         "validation P@1": meta["metrics"].get("val_precision@1"),
         "test P@1": meta["metrics"].get("test_precision@1"),
         "micro-F1 (test)": meta["metrics"].get("test_micro_f1")}
        for name in options for v, meta in reversed(models[name]["versions"].items())])
    st.dataframe(history, hide_index=True, width="stretch", column_config={
        "description": st.column_config.TextColumn(width="large"),
        "validation P@1": st.column_config.NumberColumn(format="percent"),
        "test P@1": st.column_config.NumberColumn(format="percent"),
        "micro-F1 (test)": st.column_config.NumberColumn(format="%.3f"),
    })
    st.caption("La production est la meilleure version sur la **validation** : une nouvelle version n'y passe que si "
               "elle fait mieux (le test sert seulement à mesurer). Les autres versions restent utilisables pour "
               "comparer : barre latérale, ou `?version=v1` dans l'API.")
