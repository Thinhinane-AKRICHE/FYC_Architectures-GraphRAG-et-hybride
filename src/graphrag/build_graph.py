import argparse
import json
from typing import Literal

import networkx as nx
from openai import OpenAI
from pydantic import BaseModel, Field

from commun.load_documents import PROJECT_ROOT, load_pdfs
from rag.rag import MODEL_NAME



GRAPH_FILE = PROJECT_ROOT / "data" / "graph" / "graph.json"


# ---------------------------------------------------------------------
# 1. Le schéma du graphe : ce que le modèle a le droit d'extraire
# ---------------------------------------------------------------------

EntityType = Literal[
    "Projet",
    "Produit",
    "Pièce",
    "Commande",
    "Fournisseur",
    "Équipement",
    "Logiciel",
    "Incident",
    "Étape",
    "Équipe",
    "Personne",
]

RelationType = Literal[
    "CAUSE",
    "BLOQUE",
    "DEPEND_DE",
    "UTILISE",
    "FOURNIT",
    "TRAITE",
    "CONCERNE",
    "RESPONSABLE_DE",
    "FAIT_PARTIE_DE",
]


class Entity(BaseModel):
    name: str = Field(description="Nom court et précis de l'entité")
    type: EntityType
    aliases: list[str] = Field(
        description="Autres noms de la même entité écrits dans le document"
    )


class Relation(BaseModel):
    source: str = Field(description="Nom d'une entité de la liste")
    type: RelationType
    target: str = Field(description="Nom d'une entité de la liste")
    description: str = Field(
        description="Une phrase qui explique la relation, avec les dates utiles"
    )
    quote: str = Field(
        description="Extrait continu, recopié mot pour mot du document"
    )


class DocumentGraph(BaseModel):
    entities: list[Entity]
    relations: list[Relation]


class EntityGroup(BaseModel):
    canonical_name: str = Field(description="Le nom à garder, pris dans la liste")
    duplicates: list[str] = Field(
        description="Les autres noms de la liste qui désignent la même chose"
    )


class EntityGroups(BaseModel):
    groups: list[EntityGroup]


EXTRACTION_INSTRUCTIONS = """
Tu construis un graphe de connaissances à partir d'un document d'entreprise.

Règles obligatoires :
1. Extrais uniquement ce qui est écrit dans le document.
2. Donne à chaque entité un nom précis : "Projet Alpha", "Four F-2".
   Jamais un mot générique seul, comme "projet", "four" ou "retard".
3. Dans aliases, mets les autres noms écrits dans le document,
   par exemple "Alpha" ou un numéro d'identification.
4. Une panne ou un dysfonctionnement est une entité de type Incident.
   Relie-le à l'équipement ou au logiciel touché, et à ce qu'il bloque.
5. Une étape de planning (assemblage, intégration, essais, lancement)
   est une entité de type Étape. Relie-la à son projet, aux étapes
   dont elle dépend et à l'équipe qui en est responsable.
6. Une date n'est pas une entité : écris-la dans la description de la
   relation, avec l'ancienne et la nouvelle date si elle a changé.
7. Sens des relations : "A DEPEND_DE B" signifie que A a besoin de B.
   "A CAUSE B" signifie que A provoque B.
8. Si le document dit qu'un lien n'existe pas ou n'est pas la cause,
   n'extrais pas ce lien. Précise-le dans la description d'une relation
   réelle, par exemple "livré à temps, sans rapport avec le retard".
9. N'extrais pas l'entreprise NOVATEC : elle est présente partout et
   relierait artificiellement tous les projets.
"""


RESOLUTION_INSTRUCTIONS = """
Voici les entités extraites séparément de plusieurs documents.
Regroupe celles qui désignent exactement la même chose sous des noms
différents, par exemple une pièce et son numéro d'article.

Règles obligatoires :
1. Utilise uniquement des noms de la liste, sans les modifier.
2. Ne regroupe pas deux entités seulement liées : une panne n'est pas
   l'équipement en panne, une personne n'est pas son équipe.
3. Ne regroupe jamais deux projets différents.
4. En cas de doute, ne regroupe pas.
5. Ne renvoie que les groupes qui contiennent au moins un doublon.
"""


# ---------------------------------------------------------------------
# 2. Extraction : le modèle lit chaque page et renvoie des triplets
# ---------------------------------------------------------------------

def ask_model(client, instructions, text, output_format):
    response = client.responses.parse(
        model=MODEL_NAME,
        instructions=instructions,
        input=text,
        text_format=output_format,
        max_output_tokens=16000,
        store=False,
    )

    if response.output_parsed is None:
        raise RuntimeError("Le modèle n'a pas renvoyé de résultat exploitable.")

    return response.output_parsed


def normalize(text):
    return " ".join(text.lower().replace("’", "'").split())


def extract_graph(client, document):
    text = document.page_content
    page_graph = ask_model(client, EXTRACTION_INSTRUCTIONS, text, DocumentGraph)

    for entity in page_graph.entities:
        entity.aliases = [
            alias for alias in entity.aliases
            if normalize(alias) in normalize(text)
        ]

    names = {entity.name for entity in page_graph.entities}
    checked_relations = []

    for relation in page_graph.relations:
        label = f"{relation.source} -[{relation.type}]-> {relation.target}"

        if relation.source not in names or relation.target not in names:
            print(f"  Écartée (entité inconnue) : {label}")
        elif normalize(relation.quote) not in normalize(text):
            print(f"  Écartée (extrait introuvable dans le PDF) : {label}")
        else:
            checked_relations.append(relation)

    page_graph.relations = checked_relations
    return page_graph


# ---------------------------------------------------------------------
# 3. Résolution d'entités : un seul nœud par chose réelle
# ---------------------------------------------------------------------

def find_duplicates(client, entity_types):
    entity_list = "\n".join(
        f"- {name} ({entity_type})"
        for name, entity_type in sorted(entity_types.items())
    )
    result = ask_model(
        client, RESOLUTION_INSTRUCTIONS, entity_list, EntityGroups
    )

    renamed = {}

    for group in result.groups:
        if group.canonical_name not in entity_types:
            continue

        # Si le nom à garder est déjà un doublon, on suit son remplaçant.
        kept_name = renamed.get(group.canonical_name, group.canonical_name)

        for name in group.duplicates:
            is_new = name in entity_types and name not in renamed
            if is_new and name != kept_name and name not in renamed.values():
                renamed[name] = kept_name
                print(f"  {name} => {kept_name}")

    return renamed


# ---------------------------------------------------------------------
# 4. Assemblage et sauvegarde
# ---------------------------------------------------------------------

def assemble_graph(page_graphs, renamed):
    """Réunit les graphes de toutes les pages en un seul."""
    graph = nx.MultiDiGraph()

    for document, page_graph in page_graphs:
        for entity in page_graph.entities:
            name = renamed.get(entity.name, entity.name)

            if name not in graph:
                graph.add_node(name, type=entity.type, aliases=[])

            for alias in [entity.name, *entity.aliases]:
                if alias != name and alias not in graph.nodes[name]["aliases"]:
                    graph.nodes[name]["aliases"].append(alias)

        for relation in page_graph.relations:
            source = renamed.get(relation.source, relation.source)
            target = renamed.get(relation.target, relation.target)

            if source != target:
                graph.add_edge(
                    source,
                    target,
                    type=relation.type,
                    description=relation.description,
                    quote=" ".join(relation.quote.split()),
                    file_name=document.metadata["file_name"],
                    page=document.metadata["page"],
                )

    return graph


def merge_shared_names(graph):
    """Fusionne les entités de même type qui partagent un nom ou un alias."""
    # Deux entités sont reliées dans "similar" si elles ont un nom en commun.
    similar = nx.Graph()
    similar.add_nodes_from(graph.nodes)
    first_entity = {}

    for name, entity in graph.nodes(data=True):
        for label in [name, *entity["aliases"]]:
            key = (entity["type"], normalize(label))
            similar.add_edge(name, first_entity.setdefault(key, name))

    # Chaque groupe devient un seul nœud : celui qui a le plus de relations.
    merged_names = {}

    for group in nx.connected_components(similar):
        kept_name = max(sorted(group), key=graph.degree)
        for name in sorted(group):
            merged_names[name] = kept_name
            if name != kept_name:
                print(f"  {name} => {kept_name}")

    merged_graph = nx.MultiDiGraph()

    for name, entity in graph.nodes(data=True):
        kept_name = merged_names[name]

        if kept_name not in merged_graph:
            merged_graph.add_node(kept_name, type=entity["type"], aliases=[])

        aliases = merged_graph.nodes[kept_name]["aliases"]
        for alias in [name, *entity["aliases"]]:
            if alias != kept_name and alias not in aliases:
                aliases.append(alias)

    for source, target, relation in graph.edges(data=True):
        if merged_names[source] != merged_names[target]:
            merged_graph.add_edge(
                merged_names[source], merged_names[target], **relation
            )

    return merged_graph


def save_graph(graph):
    GRAPH_FILE.parent.mkdir(parents=True, exist_ok=True)
    data = nx.node_link_data(graph, edges="relations")
    GRAPH_FILE.write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_graph():
    if not GRAPH_FILE.exists():
        raise FileNotFoundError(
            "Le graphe n'existe pas. "
            "Lancez d'abord : python -m graphrag.build_graph (depuis src)"
        )

    data = json.loads(GRAPH_FILE.read_text(encoding="utf-8"))
    return nx.node_link_graph(data, edges="relations")


def build_graph():
    documents = load_pdfs()
    client = OpenAI()

    page_graphs = []
    entity_types = {}

    for document in documents:
        print(f"\nExtraction de : {document.metadata['file_name']}")
        page_graph = extract_graph(client, document)
        page_graphs.append((document, page_graph))

        for entity in page_graph.entities:
            entity_types.setdefault(entity.name, entity.type)

        print(
            f"  {len(page_graph.entities)} entités, "
            f"{len(page_graph.relations)} relations"
        )

    print("\nFusion des entités en double...")
    renamed = find_duplicates(client, entity_types)

    graph = assemble_graph(page_graphs, renamed)

    print("\nFusion des entités qui partagent un nom...")
    graph = merge_shared_names(graph)
    save_graph(graph)

    print("\nRelations du graphe")
    for source, target, relation in graph.edges(data=True):
        print(
            f"  {source} -[{relation['type']}]-> {target}"
            f"   [{relation['file_name']}]"
        )

    print("\nGraphe terminé")
    print(f"Nombre d'entités : {graph.number_of_nodes()}")
    print(f"Nombre de relations : {graph.number_of_edges()}")
    print(f"Graphe enregistré dans : {GRAPH_FILE}")

    return graph


def merge_existing_graph():
    """Applique la fusion au graphe déjà enregistré, sans appeler OpenAI."""
    graph = load_graph()
    print("\nFusion des entités qui partagent un nom...")
    merged_graph = merge_shared_names(graph)
    save_graph(merged_graph)

    print(
        f"\nEntités : {graph.number_of_nodes()} "
        f"=> {merged_graph.number_of_nodes()}"
    )
    print(f"Relations : {merged_graph.number_of_edges()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Construction du graphe")

    parser.add_argument(
        "--merge-only",
        action="store_true",
        help="Fusionne les doublons du graphe existant, sans appeler OpenAI",
    )

    args = parser.parse_args()

    if args.merge_only:
        merge_existing_graph()
    else:
        build_graph()
