import argparse

from openai import OpenAI

from commun.evaluation import evaluate_coverage, print_coverage
from graphrag.graph_rag import build_graph_context
from graphrag.graph_search import DEFAULT_DEPTH
from hybride.hybrid_search import DEFAULT_TOP_K, search_hybrid
from rag.rag import MODEL_NAME, RAG_INSTRUCTIONS
from rag.search import DEFAULT_QUESTION


# Mêmes règles que le RAG : seul le contexte change, la comparaison est juste.
HYBRID_INSTRUCTIONS = RAG_INSTRUCTIONS + """
8. Le contexte a deux parties : des relations extraites d'un graphe et des
   passages de texte. Suis les relations pour remonter à la cause première,
   et utilise les passages pour les détails.
"""


def build_hybrid_context(result):
    """Réunit les relations du graphe et les passages de texte."""
    parts = []

    if result["facts"]:
        parts.append("=== RELATIONS DU GRAPHE ===")
        parts.append(build_graph_context(result))

    parts.append("=== PASSAGES DE TEXTE ===")
    for document in result["documents"]:
        parts.append(
            f"[{document.metadata['file_name']}]\n{document.page_content}"
        )

    return "\n\n".join(parts)


def generate_hybrid_answer(question, context):
    user_input = f"""
QUESTION :
{question}

CONTEXTE RÉCUPÉRÉ :
{context}

Réponds uniquement à ce que la question demande, avec un titre par point demandé.
Termine par les informations manquantes dans le contexte.
""".strip()

    client = OpenAI()

    response = client.responses.create(
        model=MODEL_NAME,
        instructions=HYBRID_INSTRUCTIONS,
        input=user_input,
        max_output_tokens=2000,
        store=False,
    )

    return response.output_text


def run_hybrid_rag(question, top_k, depth):
    print(f"\nLancement de l'hybride avec top_k={top_k} et depth={depth}")

    result = search_hybrid(question, top_k, depth)
    context = build_hybrid_context(result)

    print(
        f"{len(result['facts'])} relations et {len(result['documents'])} "
        f"passages transmis, {len(context)} caractères"
    )

    if question == DEFAULT_QUESTION:
        print_coverage(evaluate_coverage(context))

    answer = generate_hybrid_answer(question, context)

    print("\n" + "=" * 70)
    print("RÉPONSE GÉNÉRÉE")
    print("=" * 70)
    print(answer)

    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="RAG hybride sur le corpus Projet Alpha"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Nombre de passages de texte transmis",
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help="Nombre de sauts dans le graphe",
    )

    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="Question posée à l'hybride",
    )

    args = parser.parse_args()

    run_hybrid_rag(args.question, args.top_k, args.depth)
