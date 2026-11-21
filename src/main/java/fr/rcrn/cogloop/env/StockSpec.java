package fr.rcrn.cogloop.env;

/** Stock consommable : quantite initiale ; consomme au demarrage d'une tache, produit a sa terminaison. */
public record StockSpec(String id, int initial) {}
