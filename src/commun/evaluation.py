# Même liste que dans app.py, pour mesurer le RAG et le GraphRAG de la même façon.
EXPECTED_FACTS = {
    "Pièce critique X47": ("x47",),
    "Fournisseur Beta Mécanique": ("beta mécanique",),
    "Panne du four F-2": ("f-2",),
    "Industrialisation / cellule A3": ("industrialisation", "a3"),
    "Équipe Qualité Produit": ("qualité produit",),
    "Lancement le 6 octobre": ("6 octobre 2026",),
}


def evaluate_coverage(context):
    """Vérifie quels faits attendus sont présents dans le contexte transmis."""
    # Un retour à la ligne du PDF ne doit pas couper "Qualité\nProduit".
    context = " ".join(context.lower().split())

    return {
        label: all(keyword in context for keyword in keywords)
        for label, keywords in EXPECTED_FACTS.items()
    }


def print_coverage(coverage):
    print(f"\nFaits retrouvés : {sum(coverage.values())}/{len(coverage)}")
    for label, found in coverage.items():
        print(f"  {'oui' if found else 'NON'}  {label}")
