package fr.rcrn.cogloop.env.llm;

import fr.rcrn.cogloop.env.*;
import java.util.*;

/** Serialisation de prompts en francais pour les bras (d) "seul, objectif + contexte" et (e) "memoire et planification textuelles". */
public final class PromptSerializer {
    private PromptSerializer() {}
    static final String RULES = String.join("\n",
        "Tu pilotes un projet : des taches avec prerequis, des ressources renouvelables (capacite) et des stocks.",
        "Une tache ne demarre que si tous ses prerequis sont termines, si la capacite restante couvre le mode choisi et si les stocks couvrent sa consommation.",
        "Des interruptions (panne, annulation, retard) et des changements d'objectif peuvent survenir. Il faut terminer l'objectif avant l'echeance.",
        "Actions : START <tache> <mode> | ABORT <tache> | WAIT (avance d'une unite de temps). Reponds par UNE seule action.");

    public static Prompt action(Statement st, int time, boolean memoryArm, List<String> history, List<String> memory, String plan, StateView memState) {
        StringBuilder sb = new StringBuilder(RULES).append("\n\nENONCE :\n");
        for (String l : Renderer.statementText(st)) sb.append(l).append('\n');
        if (memoryArm) {
            sb.append("\nMEMOIRE (extraite du journal) :\n");
            for (String l : memory) sb.append(l).append('\n');
            sb.append("\nPLAN TEXTUEL (produit une fois, a suivre) :\n").append(plan.isEmpty() ? "(aucun)" : plan).append('\n');
        } else {
            sb.append("\nCONTEXTE RECENT :\n");
            for (String l : history) sb.append(l).append('\n');
        }
        sb.append("\nTemps courant : ").append(time).append(". Prochaine action ?");
        return new Prompt("ACTION", sb.toString(), st, time, memoryArm, history, memory, plan, memState);
    }

    public static Prompt plan(Statement st) {
        StringBuilder sb = new StringBuilder(RULES).append("\n\nENONCE :\n");
        for (String l : Renderer.statementText(st)) sb.append(l).append('\n');
        sb.append("\nProduis un PLAN : la suite ordonnee des taches a demarrer, une par ligne, au format \"<tache> <mode>\".");
        return new Prompt("PLAN", sb.toString(), st, 0, true, List.of(), List.of(), "", null);
    }
}
