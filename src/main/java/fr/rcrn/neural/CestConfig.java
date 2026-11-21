package fr.rcrn.neural;

/** Configuration de l'extension CEST. */
public class CestConfig {
    /** A : RCRN initial (contexte = domaine + objectif) ; B : routeur à catégories PRÉDÉFINIES ; C : contextes émergents ; D : C + mémoire. */
    public enum Variant { A_INITIAL, B_PREDEFINED_ROUTER, C_EMERGENT, D_EMERGENT_MEMORY }

    public Variant variant = Variant.C_EMERGENT;
    public int d = 32, heads = 4, hidden = 64;
    public int maxSteps = 8, constituents = 3, routerCategories = 4, memoryCapacity = 16, stackDepth = 6, skillCapacity = 12, maxNodes = 400;
    public double gateThreshold = 0.5;
    public long seed = 1;
    public double lr = 3e-3, clipNorm = 5.0;
    public int batchSize = 8;
    /** FI : interface factorisée (descripteur relationnel + gain appris sur le canal « concept »). SM : probabilité de masquage des emplacements sujet/unité (et objectif de calcul) à l'entraînement. */
    public boolean factored = false;
    public double slotMask = 0.0;
    /** Moteur de zoom (fr.rcrn.focus) : décisions lues sur des vecteurs focalisés ; nameDropout = probabilité d'anonymiser un jeton feuille par épisode (entraînement). */
    public boolean zoom = false, zoomEmergence = false, zoomMemory = false;
    public int zoomHops = 3;
    /** V3a : raisonnement RÉCURSIF — le résultat réifié reprend le rôle relationnel de ce qu'il remplace (focus de l'objectif, successeurs dans la séquence) et l'état de progression ne dépend pas de l'historique. V3b : au TEST, les jetons jamais vus en raisonnement sont traités comme anonymisés. */
    public boolean recursive = false, unfamiliarAnon = false;
    /** V4 : réécriture de graphe COMPLÈTE — les nœuds consommés quittent l'ensemble actif (ils restent dans le graphe pour la provenance) ; le résultat est un fait ordinaire qui hérite des jetons de l'accumulateur ; aucun marqueur « résultat » n'est visible des décisions. */
    public boolean activeSet = false;
    /** Canaux de la pensée réifiée (protocole récursif) : STRUCTURE = relations ABOUT/AFTER et jetons hérités par le résultat ; VECTEUR = embedding composé du résultat, projeté et injecté dans son vecteur de décision. */
    public boolean resultStructure = true, resultVector = false;
    public double nameDropout = 0.0;
    /** Diagnostic NO_COMPUTE (DX) : les jetons GOAL_* et les prédicats HAS_ID / ARRIVES_AT ne sont jamais anonymisés (éteint = comportement historique). */
    public boolean dropoutExemptGoalPred = false;
    /** GA (variante B) : la lecture « pooled » (compétence, pointeurs, opération) est une attention relationnelle focalisée depuis l'OBJECTIF (focus.rel) ; les comptes globaux pending/open/results ne sont plus lus. Exige zoom. */
    public boolean goalAttention = false;
    /** Constantes epsilon des a priori de focale log(rho + eps) : relEps = lecture de l'objectif (goalAttention), focusEps = clés / opération / contexte. Défaut 1e-3 (comportement historique). */
    public double relEps = 1e-3, focusEps = 1e-3;
    /** PLAFOND de diagnostic : le compte `pending` du résumé structurel devient le nombre de modificateurs non consommés ATTEIGNABLES depuis l'accumulateur par AFTER (parcours Java). */
    public boolean reachCount = false;
    /** JS : sélection CONJOINTE NEXT/STOP — A sans compétence ; un seul pointeur B (nœud « rien » = STOP) sans compétence ni comptes globaux ; compétence déduite de B et masquée par arité. */
    public boolean jointStop = false;
    /**
     * RB (liaison rôle / entité) : voie STRUCTURE (mot de relation + indicateurs du graphe -> distribution sur roleSlots rôles latents) séparée de la voie CONTENU (sujet),
     * liées par une mémoire clé-valeur temporaire dont le score biaise le pointeur A et dont la lecture est ajoutée au « pooled ». Exige zoom et goalAttention.
     * roleRawTokens : la voie structure lit les embeddings BRUTS du prédicat et du jeton d'objectif (true) ou les vecteurs du graphe de zoom, anonymisables (false).
     */
    public boolean roleBinding = false, roleRawTokens = true;
    public int roleSlots = 4, roleDim = 16;
    public double roleEps = 0.01;

    public CestConfig copy() {
        CestConfig c = new CestConfig();
        c.variant = variant; c.d = d; c.heads = heads; c.hidden = hidden; c.maxSteps = maxSteps; c.constituents = constituents;
        c.routerCategories = routerCategories; c.memoryCapacity = memoryCapacity; c.stackDepth = stackDepth; c.skillCapacity = skillCapacity;
        c.maxNodes = maxNodes; c.gateThreshold = gateThreshold; c.seed = seed; c.lr = lr; c.clipNorm = clipNorm; c.batchSize = batchSize; c.factored = factored; c.slotMask = slotMask; c.zoom = zoom; c.zoomEmergence = zoomEmergence; c.zoomMemory = zoomMemory; c.zoomHops = zoomHops; c.recursive = recursive; c.unfamiliarAnon = unfamiliarAnon; c.activeSet = activeSet; c.resultStructure = resultStructure; c.resultVector = resultVector; c.nameDropout = nameDropout; c.goalAttention = goalAttention; c.relEps = relEps; c.dropoutExemptGoalPred = dropoutExemptGoalPred; c.focusEps = focusEps; c.reachCount = reachCount; c.jointStop = jointStop; c.roleBinding = roleBinding; c.roleRawTokens = roleRawTokens; c.roleSlots = roleSlots; c.roleDim = roleDim; c.roleEps = roleEps;
        return c;
    }
}
