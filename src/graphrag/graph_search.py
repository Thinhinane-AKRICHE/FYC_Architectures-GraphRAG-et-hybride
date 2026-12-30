import argparse
import re

from graphrag.build_graph import load_graph, normalize
from rag.search import DEFAULT_QUESTION


DEFAULT_DEPTH = 5

# Ceux qui agissent ou subissent : on garde leurs liens avec la chaîne.
ACTOR_TYPES = {"Équipe", "Fournisseur", "Personne"}


def find_start_entities(graph, question):
    """Trouve les entités du graphe dont un nom est écrit dans la question."""
    question = normalize(question)
    start_entities = []

    for name, entity in graph.nodes(data=True):
        for label in [name, *entity["aliases"]]:
            # \b évite de trouver "Alpha" à l'intérieur d'un autre mot.
            if re.search(rf"\b{re.escape(normalize(label))}\b", question): #on vérifies simplement si le nom ou l'alias d'une entité apparaît dans la question de l'utilisateur.
                start_entities.append(name)
                break

    return start_entities


def explore_graph(graph, start_entities, depth):
    """Parcours en largeur : on suit les relations, un saut à la fois.

    On suit les relations dans les deux sens, car la cause d'un retard peut
    se trouver au début comme à la fin d'une flèche.

    On n'explore pas au-delà d'un autre projet : sinon, un fournisseur commun
    ferait passer de tout le projet Alpha à tout le projet Gamma.
    """
    distances = {name: 0 for name in start_entities}
    parents = {}
    relations = {}
    current_level = list(start_entities)

    for distance in range(1, depth + 1):
        next_level = []

        for name in current_level:
            is_other_project = (
                graph.nodes[name]["type"] == "Projet"
                and name not in start_entities
            )
            if is_other_project:
                continue

            neighbor_edges = [
                *graph.out_edges(name, keys=True),
                *graph.in_edges(name, keys=True),
            ]

            for source, target, key in neighbor_edges:
                relations.setdefault((source, target, key), distance)
                neighbor = target if source == name else source

                if neighbor not in distances:
                    distances[neighbor] = distance
                    parents[neighbor] = []
                    next_level.append(neighbor)

                # Une entité peut être atteinte par plusieurs chemins
                # aussi courts : on les retient tous.
                is_shortest = distances[neighbor] == distance
                if is_shortest and name not in parents[neighbor]:
                    parents[neighbor].append(name)

        current_level = next_level

    return distances, parents, relations


def find_incident_paths(graph, distances, parents):
    """Pour chaque incident atteint, remonte les plus courts chemins."""
    def go_back(name):
        if name not in parents:
            return [[name]]

        return [
            [name, *path]
            for parent in parents[name]
            for path in go_back(parent)
        ]

    return [
        path
        for name in distances
        if graph.nodes[name]["type"] == "Incident"
        for path in go_back(name)
    ]


def select_relations(graph, start_entities, paths, relations):
    """Ne garde que les relations utiles pour expliquer un incident.

    La chaîne contient les entités de la question et celles des chemins
    vers les incidents. On garde les relations internes à cette chaîne, et
    celles qui la relient à une équipe, un fournisseur ou une personne.
    """
    chain = set(start_entities)
    for path in paths:
        chain.update(path)

    def is_actor(name):
        return graph.nodes[name]["type"] in ACTOR_TYPES

    selected = {}

    for (source, target, key), distance in relations.items():
        inside_chain = source in chain and target in chain
        linked_actor = (source in chain and is_actor(target)) or (
            target in chain and is_actor(source)
        )

        is_effect = (
            source in chain
            and graph.nodes[source]["type"] == "Incident"
            and graph.edges[source, target, key]["type"] in {"CAUSE", "BLOQUE"}
        )

        if inside_chain or linked_actor or is_effect:
            selected[(source, target, key)] = distance

    return selected


def search_graph(question, depth=DEFAULT_DEPTH):
    graph = load_graph()
    start_entities = find_start_entities(graph, question)

    if not start_entities:
        raise ValueError(
            "Aucune entité du graphe n'est nommée dans la question. "
            "Citez par exemple un projet, un fournisseur ou une pièce."
        )

    distances, parents, relations = explore_graph(graph, start_entities, depth)
    paths = find_incident_paths(graph, distances, parents)
    relations = select_relations(graph, start_entities, paths, relations)

    facts = []
    for (source, target, key), distance in relations.items():
        facts.append(
            {
                "source": source,
                "target": target,
                "distance": distance,
                **graph.edges[source, target, key],
            }
        )

    return {
        "start_entities": start_entities,
        "depth": depth,
        "facts": facts,
        "paths": paths,
        "total_relations": graph.number_of_edges(),
    }


def display_graph_results(result):
    print("\nEntités de départ :", ", ".join(result["start_entities"]))
    print(
        f"{len(result['facts'])} relations récupérées sur "
        f"{result['total_relations']} avec depth={result['depth']}"
    )

    for fact in result["facts"]:
        print(f"\n{'=' * 70}")
        print(f"Saut : {fact['distance']}")
        print(f"{fact['source']} -[{fact['type']}]-> {fact['target']}")
        print(f"Fichier : {fact['file_name']}")
        print("-" * 70)
        print(fact["description"])
        print(f"Extrait : {fact['quote']}")

    print("\nChemins entre un incident et la question")
    for path in result["paths"]:
        print("  " + " — ".join(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Recherche dans le graphe du projet Alpha"
    )

    parser.add_argument(
        "--depth",
        type=int,
        default=DEFAULT_DEPTH,
        help="Nombre de sauts à partir des entités de la question",
    )

    parser.add_argument(
        "--question",
        type=str,
        default=DEFAULT_QUESTION,
        help="Question à rechercher",
    )

    args = parser.parse_args()

    display_graph_results(search_graph(args.question, args.depth))
