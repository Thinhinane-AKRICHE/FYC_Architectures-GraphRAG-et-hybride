import argparse

from graphrag.graph_search import DEFAULT_DEPTH, search_graph
from rag.search import DEFAULT_QUESTION, load_vector_store


DEFAULT_TOP_K = 6

# Les relations qui expliquent une chaîne : cause, blocage, besoin, acteur.
# Les autres (FAIT_PARTIE_DE, CONCERNE...) décrivent le contexte, que les
# passages de texte apportent déjà.
EXPLAINING_TYPES = {
    "CAUSE",
    "BLOQUE",
    "DEPEND_DE",
    "RESPONSABLE_DE",
    "FOURNIT",
}


def explore_chain(question, depth):
    """Étape 1 : le graphe trouve la chaîne et les incidents."""
    try:
        result = search_graph(question, depth)
    except ValueError:
        # Aucune entité reconnue : l'hybride continue avec le texte seul.
        return [], []

    facts = [
        fact for fact in result["facts"]
        if fact["type"] in EXPLAINING_TYPES
    ]

    # Un chemin commence toujours par son incident.
    incidents = list(dict.fromkeys(path[0] for path in result["paths"]))

    return facts, incidents


def fuse_rankings(rankings):
    """Étape 3 : réunit les classements à tour de rôle.

    On prend le 1er passage de chaque recherche, puis le 2e de chacune, etc.
    La question et chaque incident ont ainsi leur meilleur passage.
    """
    fused = {}

    for documents_at_same_rank in zip(*rankings):
        for document in documents_at_same_rank:
            # Un passage déjà pris garde sa première place.
            fused.setdefault(document.metadata["chunk_id"], document)

    return list(fused.values())


def search_hybrid(question, top_k=DEFAULT_TOP_K, depth=DEFAULT_DEPTH):
    facts, incidents = explore_chain(question, depth)

    # Étape 2 : une recherche vectorielle pour la question, puis une pour
    # chaque incident découvert par le graphe.
    vector_store = load_vector_store()
    all_chunks = len(vector_store.get()["ids"])
    queries = [question, *incidents]

    rankings = [
        vector_store.similarity_search(query, k=all_chunks)
        for query in queries
    ]

    return {
        "facts": facts,
        "queries": queries,
        "documents": fuse_rankings(rankings)[:top_k],
    }


def display_hybrid_results(result):
    print("\nRecherches vectorielles lancées")
    for query in result["queries"]:
        print(f"  - {query}")

    print(f"\n{len(result['facts'])} relations du graphe")
    for fact in result["facts"]:
        print(f"  {fact['source']} -[{fact['type']}]-> {fact['target']}")

    print(f"\n{len(result['documents'])} passages après fusion")
    for rank, document in enumerate(result["documents"], start=1):
        print(f"\n{'=' * 70}")
        print(f"Rang : {rank}")
        print(f"Fichier : {document.metadata['file_name']}")
        print("-" * 70)
        print(document.page_content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recherche hybride : graphe et passages de texte"
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Nombre de passages gardés après la fusion",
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
        help="Question à rechercher",
    )

    args = parser.parse_args()

    display_hybrid_results(
        search_hybrid(args.question, args.top_k, args.depth)
    )
