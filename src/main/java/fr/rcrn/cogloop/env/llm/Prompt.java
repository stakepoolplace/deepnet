package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.Statement;
import fr.rcrn.cogloop.env.StateView;
import java.util.List;

/**
 * Requete adressee a un client de langage. kind = "ACTION" (prochaine action) ou "PLAN" (plan textuel produit une seule fois).
 * `text` est le prompt complet en francais (clients externes) ; les champs structures servent aux clients locaux qui construisent leur propre format.
 */
public record Prompt(String kind, String text, Statement statement, int time, boolean memoryArm, List<String> historyLines, List<String> memoryLines,
                     String planText, StateView memoryState) {}
