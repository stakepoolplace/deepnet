package fr.rcrn.evaluation;

import java.util.*;

/** Rapport Markdown du benchmark CEST : moyennes ± IC95 (Student) sur les graines, ablations, comparaisons appariées, coûts. */
public final class CestReport {
    private CestReport() { }

    private static String ms(List<Double> xs, boolean pct) {
        List<Double> v = new ArrayList<>();
        for (Double x : xs) if (x != null && !x.isNaN()) v.add(pct ? 100 * x : x);
        if (v.isEmpty()) return "n/a";
        double[] mc = BenchmarkRunner.meanCi(v);
        return String.format(Locale.ROOT, pct ? "%.1f ± %.1f" : "%.2f ± %.2f", mc[0], mc[1]);
    }

    private static List<Double> col(List<CestBenchmark.RunResult> rs, String key) {
        List<Double> out = new ArrayList<>();
        for (CestBenchmark.RunResult r : rs) out.add(r.m.get(key));
        return out;
    }

    private static double signP(int b, int c) { return BenchmarkRunner.signPublic(b, c); }

    public static String main(List<CestBenchmark.RunResult> res, int n, int epochs, int seeds) {
        Map<String, List<CestBenchmark.RunResult>> by = new LinkedHashMap<>();
        for (CestBenchmark.RunResult r : res) by.computeIfAbsent(r.variant, k -> new ArrayList<>()).add(r);
        StringBuilder sb = new StringBuilder("# Benchmark CEST (régime principal)\n\n");
        sb.append(String.format(Locale.ROOT, "Graines : %d · epochs : %d · épisodes d'entraînement : base n=%d par famille · moyenne ± IC95 (Student) sur les graines · jeux de test à graines fixes, exclus de l'entraînement par construction.\n\n", seeds, epochs, n));
        sb.append("Variantes : **A** RCRN initial (contexte = domaine + objectif) · **B** routeur à 4 contextes PRÉDÉFINIS · **C** contextes émergents · **D** C + mémoire de contextes.\n\n");

        String[][] rows = {
                { "end_to_end_reasoning_accuracy (IID, %)", "IID.end_to_end", "p" },
                { "skill_activation_accuracy (IID, %)", "IID.skill_accuracy", "p" },
                { "operation_selection_accuracy (IID, %)", "IID.operation_accuracy", "p" },
                { "operand_selection_accuracy (IID, %)", "IID.operand_accuracy", "p" },
                { "contextual_attention_relevance (masse sur les opérandes de référence, %)", "IID.attention_relevance", "p" },
                { "  … même modèle, contexte supprimé de l'attention (%)", "IID.attention_relevance_no_context", "p" },
                { "context_emergence_accuracy (IID, %)", "IID.context_emergence", "p" },
                { "context_composition_accuracy (COMPOSITIONAL, %)", "COMPOSITIONAL.context_composition", "p" },
                { "context_return_accuracy (épisodes imbriqués, IID, %)", "IID.context_return", "p" },
                { "cross_domain_transfer_accuracy (NEW_SURFACE, %)", "NEW_SURFACE.end_to_end", "p" },
                { "compositional_generalization (COMPOSITIONAL, %)", "COMPOSITIONAL.end_to_end", "p" },
                { "context_reuse_accuracy (CONVENTION, épisodes de test, %)", "CONVENTION.context_reuse", "p" },
                { "contrôle négatif : lecture seule, mêmes faits (CONTROL_LOOKUP, %)", "CONTROL_LOOKUP.end_to_end", "p" },
                { "contrôle négatif : calcul, mêmes faits (CONTROL_COMPUTE, %)", "CONTROL_COMPUTE.end_to_end", "p" },
        };
        sb.append("## Résultats\n\n| Métrique | " + String.join(" | ", by.keySet()) + " |\n|---|" + "---|".repeat(by.size()) + "\n");
        for (String[] row : rows) {
            StringBuilder line = new StringBuilder("| " + row[0] + " |");
            for (List<CestBenchmark.RunResult> rs : by.values()) line.append(" ").append(ms(col(rs, row[1]), true)).append(" |");
            sb.append(line).append("\n");
        }

        sb.append("\n## Ablation de la mémoire (variante D, même modèle, mémoire active ou non au test)\n\n| Condition | context_reuse_accuracy (%) | end_to_end sur CONVENTION (%) |\n|---|---|---|\n");
        List<CestBenchmark.RunResult> d = by.getOrDefault("D_EMERGENT_MEMORY", List.of());
        if (!d.isEmpty()) {
            sb.append("| avec mémoire | ").append(ms(col(d, "CONVENTION.context_reuse"), true)).append(" | ").append(ms(col(d, "CONVENTION.end_to_end"), true)).append(" |\n");
            sb.append("| sans mémoire (ablation) | ").append(ms(col(d, "CONVENTION_NO_MEMORY.context_reuse"), true)).append(" | ").append(ms(col(d, "CONVENTION_NO_MEMORY.end_to_end"), true)).append(" |\n");
        }

        sb.append("\n## Réussite par famille (IID, %)\n\n| Famille | " + String.join(" | ", by.keySet()) + " |\n|---|" + "---|".repeat(by.size()) + "\n");
        for (String f : List.of("EXPLICIT", "IMPLICIT_PHYS", "IMPLICIT_TEMP", "NESTED", "NO_COMPUTE")) {
            StringBuilder line = new StringBuilder("| " + f + " |");
            for (List<CestBenchmark.RunResult> rs : by.values()) line.append(" ").append(ms(col(rs, "IID.family." + f), true)).append(" |");
            sb.append(line).append("\n");
        }
        sb.append("\n## Coûts\n\n| Variante | paramètres | entraînement (s) | mémoire allouée par l'entraînement (Mo, ≠ pic) | inférence (ms/épisode) | nœuds du graphe | nœuds contextuels | pas de raisonnement | gradients finis |\n|---|---|---|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<CestBenchmark.RunResult>> e : by.entrySet()) {
            List<Double> tr = new ArrayList<>(), mem = new ArrayList<>();
            boolean fin = true;
            for (CestBenchmark.RunResult r : e.getValue()) { tr.add(r.trainSeconds); mem.add(r.allocatedMB); fin &= r.finite; }
            sb.append(String.format(Locale.ROOT, "| %s | %d | %s | %s | %s | %s | %s | %s | %s |\n", e.getKey(), e.getValue().get(0).params, ms(tr, false), ms(mem, false),
                    ms(col(e.getValue(), "IID.inference_ms"), false), ms(col(e.getValue(), "IID.graph_nodes"), false), ms(col(e.getValue(), "IID.context_nodes"), false),
                    ms(col(e.getValue(), "IID.steps"), false), fin ? "oui" : "NON"));
        }

        sb.append("\n## Comparaisons appariées (épisode par épisode, graines cumulées ; test des signes, indicatif)\n\n| Comparaison | jeu | 1er meilleur | 1er pire | p |\n|---|---|---|---|---|\n");
        String[][] pairs = { { "D_EMERGENT_MEMORY", "C_EMERGENT", "CONVENTION" }, { "D_EMERGENT_MEMORY", "A_INITIAL", "CONVENTION" }, { "C_EMERGENT", "A_INITIAL", "IID" },
                { "C_EMERGENT", "B_PREDEFINED_ROUTER", "IID" }, { "C_EMERGENT", "B_PREDEFINED_ROUTER", "COMPOSITIONAL" }, { "C_EMERGENT", "A_INITIAL", "COMPOSITIONAL" },
                { "C_EMERGENT", "B_PREDEFINED_ROUTER", "NEW_SURFACE" }, { "C_EMERGENT", "A_INITIAL", "NEW_SURFACE" } };
        for (String[] p : pairs) {
            int better = 0, worse = 0;
            for (CestBenchmark.RunResult a : by.getOrDefault(p[0], List.of())) for (CestBenchmark.RunResult b : by.getOrDefault(p[1], List.of())) {
                if (a.seed != b.seed || !a.flags.containsKey(p[2]) || !b.flags.containsKey(p[2])) continue;
                boolean[] x = a.flags.get(p[2]), y = b.flags.get(p[2]);
                for (int i = 0; i < x.length; i++) { if (x[i] && !y[i]) better++; if (!x[i] && y[i]) worse++; }
            }
            sb.append(String.format(Locale.ROOT, "| %s contre %s | %s | %d | %d | %s |\n", p[0], p[1], p[2], better, worse, fmtP(signP(better, worse))));
        }
        sb.append("\n_Sur CONVENTION les flags couvrent tous les épisodes (démonstration comprise) ; la démonstration est résolue par les 4 variantes, l'écart vient des épisodes de test._\n");
        return sb.toString();
    }

    static String fmtP(double p) { return p < 1e-4 ? "<1e-4" : String.format(Locale.ROOT, "%.4f", p); }

    public static String strict(List<CestBenchmark.RunResult> res, int n, int epochs, int seeds) {
        Map<String, List<CestBenchmark.RunResult>> by = new LinkedHashMap<>();
        for (CestBenchmark.RunResult r : res) by.computeIfAbsent(r.variant, k -> new ArrayList<>()).add(r);
        StringBuilder sb = new StringBuilder("# Transfert STRICT : entraînement sur quantités physiques SEULEMENT, test sur contraintes temporelles\n\n");
        sb.append(String.format(Locale.ROOT, "Graines : %d · epochs : %d · n=%d. L'entraînement ne contient AUCUN épisode temporel (ni heures, ni durées, ni mots BEFORE_BY/AFTER_BY) ; les concepts temporels sont seulement ancrés (composition des faits, sans supervision de raisonnement). Test : mots abstraits REL_PLUS / REL_MINUS appris sur des quantités, appliqués à des heures absolues et des durées.\n\n", seeds, epochs, n));
        sb.append("| Variante | quantités physiques (IID, %) | contraintes temporelles inédites (%) | compétence (%) | opération (%) | opérandes (%) |\n|---|---|---|---|---|---|\n");
        for (Map.Entry<String, List<CestBenchmark.RunResult>> e : by.entrySet()) {
            sb.append(String.format(Locale.ROOT, "| %s | %s | %s | %s | %s | %s |\n", e.getKey(), ms(col(e.getValue(), "IID_PHYSICAL.end_to_end"), true), ms(col(e.getValue(), "TEMPORAL_RELWORDS.end_to_end"), true),
                    ms(col(e.getValue(), "TEMPORAL_RELWORDS.skill_accuracy"), true), ms(col(e.getValue(), "TEMPORAL_RELWORDS.operation_accuracy"), true), ms(col(e.getValue(), "TEMPORAL_RELWORDS.operand_accuracy"), true)));
        }
        return sb.toString();
    }
}
