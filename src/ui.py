"""Web interface (Streamlit) on top of the tag API: it only calls the API, it never loads a model itself.
Models, versions, cut-offs, metrics and examples all come from the API: a new version appears here by itself.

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
# a large file can take minutes on the small CPU of a free hosting
TIMEOUT = float(os.environ.get("API_TIMEOUT", "600"))
MAX_CARDS = 6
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
    if response.status_code not in (200, 201):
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


def show_prediction(result: dict) -> None:
    threshold = result["threshold"]
    st.markdown("**Tags suggérés**")
    st.markdown(chips(result["tags"]), unsafe_allow_html=True)
    st.markdown(f'<span class="muted">Version {html.escape(result["version"])} · scores des {len(result["top_k"])} '
                f'meilleurs tags — au-dessus du seuil ({threshold:.0%}), le tag est suggéré.</span>',
                unsafe_allow_html=True)
    st.altair_chart(score_chart(result["top_k"], threshold), width="stretch")


def use_example(text: str) -> None:
    st.session_state["title"] = st.session_state["asked"] = text


def send_feedback(result: dict, useful: bool) -> None:
    try:
        call("POST", "/v1/feedback", json={
            "title": result["title"], "model": result["model"], "version": result["version"], "useful": useful,
            "suggested_tags": result["tags"], "correct_tags": st.session_state.get("correct_tags", [])})
        st.session_state["feedback_message"] = "Merci, votre avis est enregistré."
    except RuntimeError as e:
        st.session_state["feedback_message"] = str(e)


def refresh_models() -> None:
    try:
        changes = call("POST", "/v1/models/refresh", headers={"X-API-Key": os.environ.get("ADMIN_KEY", "")})
    except RuntimeError as e:
        st.session_state["refresh_message"] = str(e)
        return
    parts = [f"{text} : {', '.join(changes[key])}" for key, text in
             [("added", "ajoutées"), ("removed", "retirées"), ("rejected", "refusées par les tests")] if changes[key]]
    if changes["sync"]["error"]:
        parts.append("le registre de modèles est injoignable")
    st.session_state["refresh_message"] = "Versions " + " · ".join(parts) if parts else "Aucune nouvelle version."


st.set_page_config(page_title="Tags StackOverflow", page_icon="🏷️", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown('<div class="hero"><h1>🏷️ Suggestion de tags StackOverflow</h1>'
            "<p>Écrivez le titre d'une question : le modèle propose les tags les plus probables.</p></div>", unsafe_allow_html=True)

# --- Sidebar: API status and settings
with st.sidebar:
    st.markdown("### ⚙️ Réglages")
    try:
        catalog = call("GET", "/v1/models")
        examples = call("GET", "/v1/examples")["examples"]
    except RuntimeError as e:
        st.error(str(e))
        st.stop()
    definitions = catalog["definitions"]
    models = catalog["models"]  # name -> {"production": version, "versions": {version: {metrics, threshold, ...}}}
    if not models:
        st.error("L'API ne sert aucun modèle : lancez `python src/train.py`.")
        st.stop()
    st.markdown('<span class="status">API connectée</span>', unsafe_allow_html=True)
    options = list(models)  # the API gives the best first, which is also its default
    pick = st.radio if len(options) <= 5 else st.selectbox  # a long list becomes a searchable menu
    model = pick("Modèle", options, format_func=lambda m: models[m]["label"])

    production = models[model]["production"]
    versions = list(models[model]["versions"])[::-1]  # newest first

    def version_label(v: str) -> str:
        p1 = models[model]["versions"][v]["metrics"].get("test_precision@1")
        score = "" if p1 is None else f" · {p1:.0%}"
        return f"{v} — production{score}" if v == production else f"{v}{score}"

    version = st.selectbox("Version", versions, index=versions.index(production), format_func=version_label,
                           key=f"version_{model}", help=definitions["production"])
    if version != production:
        st.info(f"Version de test : la production reste **{production}**.", icon="🧪")
    tuned = models[model]["versions"][version]["threshold"]
    threshold = st.slider("Seuil de décision (cut-off)", 0.0, 1.0, float(tuned), 0.01,
                          key=f"threshold_{model}_{version}",
                          help=definitions["threshold"])
    st.caption(f"Seuil par défaut de {version} : {tuned:.2f}")
    try:
        effect = call("GET", f"/v1/models/{model}/cutoffs", params={"version": version})["rows"]
    except RuntimeError:
        effect = []
    if effect:
        row = min(effect, key=lambda e: abs(e["threshold"] - threshold))
        st.caption(f"À ce seuil, sur la validation : **{row['precision']:.0%}** des tags suggérés sont justes "
                   f"(précision) et **{row['recall']:.0%}** des vrais tags sont trouvés (rappel).")
    k = st.slider("Nombre de tags affichés", 1, 10, 5)
    metrics = models[model]["versions"][version]["metrics"]
    if "test_precision@1" in metrics:
        st.metric(f"Tag n°1 correct (test, {version})", f"{metrics['test_precision@1']:.0%}",
                  help="precision@1 : " + definitions["precision@1"])
    st.button("🔄 Chercher de nouvelles versions", on_click=refresh_models, width="stretch")
    if message := st.session_state.pop("refresh_message", None):
        st.caption(message)
    st.caption(f"API : {API_URL}")


single, batch, about = st.tabs(["✏️ Une question", "📄 Un fichier de questions", "ℹ️ Les modèles"])

# --- One question
with single:
    st.text_input("Titre de la question", key="title", placeholder=examples[0])
    cols = st.columns([1.3, 1.3, 4])
    run = cols[0].button("Suggérer des tags", type="primary", width="stretch")
    compare = cols[1].toggle("Comparer les modèles", key="compare", disabled=len(models) < 2)
    others = [m for m in options if m != model]
    most = catalog["max_compared"] - 1
    if compare and len(others) > most:
        others = st.multiselect("Comparer avec", others, default=others[:most], max_selections=most,
                                format_func=lambda m: models[m]["label"], key=f"others_{model}")
    st.markdown('<span class="muted">Exemples :</span>', unsafe_allow_html=True)
    example_cols = st.columns(len(examples))
    for col, example in zip(example_cols, examples):
        col.button(example, on_click=use_example, args=(example,), width="stretch")

    if run:
        st.session_state["asked"] = st.session_state.get("title", "").strip()
        if not st.session_state["asked"]:
            st.warning("Écrivez un titre de question.")
    # The question stays on screen: moving the cut-off or changing the version updates its tags at once.
    if title := st.session_state.get("asked"):
        st.markdown(f'<span class="muted">Question : {html.escape(title)}</span>', unsafe_allow_html=True)
        chosen = {"model": model, "version": version, "threshold": threshold}
        try:
            if compare:  # the other models: production version, own cut-off
                candidates = [chosen] + [{"model": m} for m in others]
                results = call("POST", "/v1/predict/compare", params={"k": k},
                               json={"title": title, "candidates": candidates})["predictions"]
            else:
                results = [call("POST", "/v1/predict", json={"title": title}, params={**chosen, "k": k})]
        except RuntimeError as e:
            st.error(str(e))
        else:
            for col, result in zip(st.columns(len(results), gap="large"), results):
                with col:
                    if compare:
                        st.markdown(f"#### {models[result['model']]['label']} · {result['version']}")
                    show_prediction(result)
            if not compare:
                with st.expander("Ces tags sont-ils corrects ?"):
                    try:
                        tags = call("GET", "/v1/tags", params={"model": model, "version": version})["tags"]
                    except RuntimeError:
                        tags = []
                    st.multiselect("Les bons tags (facultatif)", sorted(tags), key="correct_tags", max_selections=10)
                    yes, no, _ = st.columns([1, 1, 3])
                    yes.button("👍 Oui", on_click=send_feedback, args=(results[0], True), width="stretch")
                    no.button("👎 Non", on_click=send_feedback, args=(results[0], False), width="stretch")
                if message := st.session_state.pop("feedback_message", None):
                    st.caption(message)

# --- A file of questions
with batch:
    st.markdown(definitions["file"])
    speeds = [f"{models[m]['label']} ≈ {ms:.0f} ms par titre" for m in dict.fromkeys([model, *options[:3]])
              if (ms := models[m]["versions"][models[m]["production"]]["ms_per_title"]) is not None]
    if speeds:
        st.caption("Vitesse mesurée par l'API : " + " · ".join(speeds))
    uploaded = st.file_uploader("Fichier", type=catalog["file_types"], label_visibility="collapsed")
    if uploaded is not None and st.button("Analyser le fichier", type="primary", width="stretch"):
        try:
            with st.spinner("Prédiction en cours…"):
                result = call("POST", "/v1/predict/batch",
                              params={"model": model, "version": version, "threshold": threshold, "k": k},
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
            c1.metric(f"Questions analysées ({model} {result['version']})", result["count"])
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
    criterion = call("GET", "/v1/metrics")["success_criterion"]["minimum"]
    prod = {n: models[n]["versions"][models[n]["production"]] for n in options}
    p1s = {n: prod[n]["metrics"].get("test_precision@1") for n in options}
    best = max(p1s, key=lambda n: p1s[n] or 0)
    cards = []
    for name in options[:MAX_CARDS]:
        p1, f1 = p1s[name], prod[name]["metrics"].get("test_micro_f1")
        badge = '<span class="badge">objectif atteint</span>' if p1 and p1 >= criterion else ""
        cards.append(
            f'<div class="card{" best" if name == best else ""}">'
            f'<h3>{html.escape(models[name]["label"])}{badge}</h3>'
            f'<p class="what">{html.escape(models[name]["summary"])}</p>'
            f'<div class="big">{"—" if p1 is None else f"{p1:.0%}"}</div><div class="label">tag n°1 correct (test)</div>'
            + (f'<div class="label" style="margin-top:.5rem">micro-F1 : {f1:.2f}</div>' if f1 is not None else "")
            + f'<div class="label">en production : {html.escape(models[name]["production"])}</div>'
            + "</div>")
    st.markdown('<div class="cards">' + "".join(cards) + "</div>", unsafe_allow_html=True)
    if len(options) > MAX_CARDS:
        st.caption(f"Les {MAX_CARDS} meilleurs modèles sur {len(options)} ; tous sont dans le tableau.")
    st.caption(f"Objectif : tag n°1 correct pour ≥ {criterion:.0%} des questions de test · "
               f"{max(p['n_tags'] for p in prod.values())} tags.")

    st.markdown("#### Versions")
    history = pd.DataFrame([
        {"modèle": name, "version": v,
         "statut": "✅ production" if v == models[name]["production"] else "",
         "tests techniques": "✅ réussis" if meta["tests"] == "passed" else "au premier chargement",
         "seuil": meta["threshold"], "description": meta.get("description", ""), "créée le": meta.get("created"),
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
    st.caption(definitions["production"])

    st.markdown("#### Suivi en production")
    try:
        follow = call("GET", "/v1/monitoring")
    except RuntimeError as e:
        st.error(str(e))
    else:
        memory, single_route = follow["memory"], follow["routes"].get("/v1/predict")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Prédictions demandées", follow["requests"])
        c2.metric("Erreurs", follow["errors"])
        c3.metric("Réponse (médiane)", f"{single_route['p50_ms']:.0f} ms" if single_route else "—")
        c4.metric("Mémoire", f"{memory['used_mb']:.0f} Mo" if memory["used_mb"] is not None else "—",
                  help="" if memory["limit_mb"] is None else f"Limite : {memory['limit_mb']:.0f} Mo")
        st.caption(f"Depuis le dernier démarrage de l'API, il y a {follow['uptime_s'] // 60} min.")
        states = {"ok": "✅ stable", "alert": "⚠️ dérive détectée", "not_enough_data": "pas encore assez de titres",
                  "no_reference": "pas de référence"}
        for drift in follow["drift"]:
            psi = "" if drift["psi"] is None else f", PSI {drift['psi']:.2f}"
            st.markdown(f"- {drift['model']} {drift['version']} : {states.get(drift['status'], drift['status'])} "
                        f"({drift['titles']} titres{psi})")
        st.caption(definitions["drift"])
