package fr.rcrn.cogloop.env;

/** Ressource renouvelable (machine, equipe...) : capacite de base ; occupee pendant l'execution d'une tache. */
public record ResourceSpec(String id, int capacity) {}
