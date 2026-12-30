import argparse

from openai import OpenAI

from commun.evaluation import evaluate_coverage, print_coverage
from graphrag.graph_search import DEFAULT_DEPTH, search_graph
from rag.rag import MODEL_NAME, RAG_INSTRUCTIONS
from rag.search import DEFAULT_QUESTION


# Mêmes règles que le RAG : seul le contexte change, la comparaison est juste.
GRAPH_INSTRUCTIONS = RAG_INSTRUCTIONS + """
8. Le contexte est une liste de relations extraites d'un graphe.
   Relie-les entre elles pour remonter à la cause première.
"""


def build_graph_context(result):
    """Transforme les relations récupérées en texte lisible par le modèle."""
    # Une ligne par relation : la citation reste dans graph.json comme preuve,
    # mais elle répète la description, donc on ne l'envoie pas au modèle.
    context_lines = [
        f"{fact['source']} -[{fact['type']}]-> {fact['target']} : "
        f"{fact['description']} [{fact['file_name']}]"
        for fact in result["facts"]
    ]

    return "\n".join(context_lines)


def generate_graph_answer(question, context):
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
        instructions=GRAPH_INSTRUCTIONS,
        input=user_input,
        max_output_tokens=2000,
        store=False,
    )

    return response.output_text


def run_graph_rag(question, depth):
    print(f"\nLancement du GraphRAG avec depth={depth}")

    result = search_graph(question, depth)
    context = build_graph_context(result)

    print("Entités de départ :", ", ".join(result["start_entities"]))
    print(
        f"Relations transmises : {len(result['facts'])}"
        f"/{result['total_relations']}"
    )

    if question == DEFAULT_QUESTION:
        print_coverage(evaluate_coverage(context))

    answer = generate_graph_answer(question, context)

    print("\n" + "=" * 70)
    print("RÉPONSE GÉNÉRÉE")
    print("=" * 70)
    print(answer)

    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="GraphRAG sur le corpus Projet Alpha"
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
        help="Question posée au GraphRAG",
    )

    args = parser.parse_args()

    run_graph_rag(question=args.question, depth=args.depth)
