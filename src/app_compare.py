import streamlit as st

from commun.evaluation import evaluate_coverage
from graphrag.graph_rag import build_graph_context, generate_graph_answer
from graphrag.graph_search import DEFAULT_DEPTH, search_graph
from hybride.hybrid_rag import build_hybrid_context, generate_hybrid_answer
from hybride.hybrid_search import DEFAULT_TOP_K, search_hybrid
from rag.rag import build_context, generate_answer
from rag.search import DEFAULT_QUESTION, search_documents


QUESTIONS = {
    "Question globale": DEFAULT_QUESTION,
    "Question locale": (
        "Quel incident s'est produit chez Beta Mécanique et quelles pièces "
        "sont concernées ?"
    ),
    "Question piège": (
        "Beta Mécanique est-elle responsable du retard du projet Gamma ?"
    ),
    "Question sans entité": (
        "Quels sont les risques qui restent sur le planning ?"
    ),
}


def run_rag_side(question, top_k):
    results = search_documents(question=question, top_k=top_k)

    context = build_context(results)

    return {
        "context": context,
        "answer": generate_answer(question=question, results=results),
        "summary": f"{len(results)} passages transmis (top_k = {top_k})",
    }


def run_graph_side(question, depth):
    result = search_graph(question, depth)
    context = build_graph_context(result)

    return {
        "context": context,
        "answer": generate_graph_answer(question, context),
        "summary": (
            f"{len(result['facts'])} relations transmises sur "
            f"{result['total_relations']} (profondeur = {depth})"
        ),
        "graph": result,
    }


def run_hybrid_side(question, top_k, depth):
    result = search_hybrid(question, top_k, depth)
    context = build_hybrid_context(result)

    return {
        "context": context,
        "answer": generate_hybrid_answer(question, context),
        "summary": (
            f"{len(result['facts'])} relations et "
            f"{len(result['documents'])} passages transmis"
        ),
    }


def run_side(function, *arguments):
    """Une erreur d'un côté ne doit pas masquer le résultat de l'autre."""
    try:
        return function(*arguments)
    except Exception as error:
        return {"error": str(error)}


def draw_graph(result):
    """Décrit le graphe au format DOT, que Streamlit sait dessiner."""
    def quote(text):
        return '"' + text.replace('"', "'") + '"'

    path_entities = {name for path in result["paths"] for name in path}
    lines = [
        "digraph {",
        "rankdir=LR",
        'node [shape=box style="rounded,filled" fillcolor=white]',
    ]

    for name in result["start_entities"]:
        lines.append(f"{quote(name)} [fillcolor=lightblue]")

    for name in sorted(path_entities - set(result["start_entities"])):
        lines.append(f"{quote(name)} [fillcolor=orange]")

    for fact in result["facts"]:
        lines.append(
            f"{quote(fact['source'])} -> {quote(fact['target'])} "
            f"[label={quote(fact['type'])} fontsize=10]"
        )

    lines.append("}")
    return "\n".join(lines)


def display_side(side, question):
    if "error" in side:
        st.error(side["error"])
        return

    st.caption(f"{side['summary']}, {len(side['context'])} caractères")

    if question == DEFAULT_QUESTION:
        coverage = evaluate_coverage(side["context"])
        st.metric("Faits retrouvés", f"{sum(coverage.values())}/{len(coverage)}")

        with st.expander("Voir la couverture de la chaîne Alpha"):
            for label, found in coverage.items():
                st.write(f"{'✅' if found else '❌'} {label}")

    st.markdown(side["answer"])

    with st.expander("Voir le contexte transmis au modèle"):
        st.text(side["context"])


st.set_page_config(
    page_title="RAG, GraphRAG et hybride — Projet Alpha",
    page_icon="🕸️",
    layout="wide",
)

st.title("🕸️ RAG, GraphRAG et hybride — Projet Alpha")
st.write("La même question, le même modèle, les mêmes règles : seul le contexte change.")

with st.sidebar:
    st.header("Paramètres de l'expérience")
    top_k = st.slider("RAG : nombre de passages (top_k)", 1, 14, 9)
    depth = st.slider("GraphRAG : nombre de sauts", 1, 6, DEFAULT_DEPTH)
    hybrid_top_k = st.slider(
        "Hybride : nombre de passages", 1, 14, DEFAULT_TOP_K
    )

label = st.radio("Question de démonstration", list(QUESTIONS), horizontal=True)
question = st.text_area("Question", QUESTIONS[label])

if st.button("Comparer", type="primary"):
    with st.spinner("Recherche et génération des trois réponses..."):
        st.session_state.comparison = {
            "question": question,
            "rag": run_side(run_rag_side, question, top_k),
            "graph": run_side(run_graph_side, question, depth),
            "hybrid": run_side(
                run_hybrid_side, question, hybrid_top_k, depth
            ),
        }

if "comparison" in st.session_state:
    comparison = st.session_state.comparison
    rag_column, graph_column, hybrid_column = st.columns(3)

    with rag_column:
        st.header("RAG")
        display_side(comparison["rag"], comparison["question"])

    with graph_column:
        st.header("GraphRAG")
        display_side(comparison["graph"], comparison["question"])

    with hybrid_column:
        st.header("Hybride")
        display_side(comparison["hybrid"], comparison["question"])

    if "graph" in comparison["graph"]:
        st.header("Le graphe parcouru")
        st.caption(
            "Bleu : entités nommées dans la question. "
            "Orange : chemin entre la question et un incident."
        )
        st.graphviz_chart(draw_graph(comparison["graph"]["graph"]))
