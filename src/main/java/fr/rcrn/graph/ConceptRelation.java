package fr.rcrn.graph;

/** Arête typée source --type--> cible. */
public record ConceptRelation(String source, String target, RelationType type) { }
