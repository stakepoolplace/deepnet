package fr.rcrn.diagnostics;

import fr.rcrn.concept.ConceptEncoder;
import fr.rcrn.evaluation.CestTraining;
import fr.rcrn.math.Operation;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;

import java.io.File;
import java.nio.file.Files;
import java.util.*;
import java.util.concurrent.*;

/**
 * Diagnostic expérimental de l'ÉCHEC du transfert physique -> temporel (modèles entraînés en régime PHYSICAL_ONLY) et de la généralisation
 * compositionnelle (modèles du régime principal). Ne modifie ni les jeux de test, ni les métriques, ni aucun seuil.
 *   train   : entraîne (si absents) les modèles PHYSICAL_ONLY des variantes A et C, graines 1..3
 *   analyze : exécute tout le diagnostic et écrit experiments/diagnostics/transfer_diagnostic.md
 */
public final class TransferDiagnostics {
    static final int N = 500, EPOCHS = 24;
    static final long[] SEEDS = { 1, 2, 3 };
    static final CestConfig.Variant[] VARIANTS = { CestConfig.Variant.A_INITIAL, CestConfig.Variant.C_EMERGENT };

    static File modelFile(CestConfig.Variant v, long seed) { return new File("experiments/models/strict_" + v + "_seed" + seed + ".json"); }

    public static void main(String[] args) throws Exception {
        if (args.length > 0 && args[0].equals("train")) train();
        else if (args.length > 0 && args[0].equals("residual")) residual();
        else analyze();
    }

    static void train() throws Exception {
        ExecutorService ex = Executors.newFixedThreadPool(6);
        List<Future<?>> fs = new ArrayList<>();
        for (CestConfig.Variant v : VARIANTS) for (long seed : SEEDS) {
            if (modelFile(v, seed).exists()) continue;
            fs.add(ex.submit(() -> {
                CestConfig cfg = new CestConfig();
                cfg.variant = v;
                cfg.seed = seed;
                CestModel m = new CestModel(cfg);
                CestTraining.train(m, new CestData(seed, N, CestData.Regime.PHYSICAL_ONLY), EPOCHS, true, null);
                CestModelSerializer.save(m, modelFile(v, seed));
                System.out.println("modèle entraîné : " + v + " graine " + seed);
                return null;
            }));
        }
        for (Future<?> f : fs) f.get();
        ex.shutdown();
    }

    /** Diagnostic RÉSIDUEL des modèles évolués sur S1 (pas de réglage : lecture seule, pour dire ce qui reste en cause). */
    static void residual() throws Exception {
        CestData data = new CestData(1, N, CestData.Regime.PHYSICAL_ONLY);
        List<CestScenario> s1 = TransferBenchmark.subsets(data).get("S1");
        StringBuilder md = new StringBuilder("# Diagnostic résiduel des modèles évolués (S1, substitution temporel → vocabulaire physique)\n\nLecture seule : aucun réglage n'est fait à partir de ces tableaux ; toute évolution ultérieure exigerait un nouveau pré-enregistrement.\n\n");
        for (String label : List.of("A_FI", "A_FI_SM")) {
            List<CestModel> ms = new ArrayList<>();
            for (long sd : SEEDS) ms.add(CestModelSerializer.load(new File("experiments/models/transfer_" + label + "_physical_seed" + sd + ".json")));
            md.append("## ").append(label).append("\n\n").append(STAGE_HEAD);
            md.append(stageRow("S1 inchangé (jetons temporels)", map(ms, m -> Stages.run(m, s1, Set.of()))));
            for (String f : ScenarioSwap.FACTORS) md.append(stageRow("seulement " + f + " -> physique", map(ms, m -> Stages.run(m, ScenarioSwap.swapAll(s1, Set.of(f), true), Set.of()))));
            md.append(stageRow("TOUT -> physique", map(ms, m -> Stages.run(m, ScenarioSwap.swapAll(s1, ScenarioSwap.FACTORS, true), Set.of()))));
            for (String f : ScenarioSwap.FACTORS) {
                Set<String> all = new LinkedHashSet<>(ScenarioSwap.FACTORS);
                all.remove(f);
                md.append(stageRow("tout SAUF " + f, map(ms, m -> Stages.run(m, ScenarioSwap.swapAll(s1, all, true), Set.of()))));
            }
            double[] gate = new double[ms.size()];
            for (int k = 0; k < gate.length; k++) { double a = 0; for (double x : ms.get(k).gate.v) a += Math.abs(x); gate[k] = a / ms.get(k).gate.v.length; }
            md.append("\nGain moyen |g| du canal concept (init 0) : ").append(cellRaw(gate)).append("\n\n");
        }
        new File("experiments/diagnostics").mkdirs();
        Files.writeString(new File("experiments/diagnostics/residual_evolved.md").toPath(), md.toString());
        System.out.println(md);
    }

    // ------------------------------------------------------------------------------------------------ utilitaires
    static List<CestScenario> scen(List<CestSession> l) { List<CestScenario> o = new ArrayList<>(); for (CestSession s : l) o.add(s.episodes.get(0)); return o; }

    static List<CestScenario> only(List<CestScenario> l, String... fams) {
        Set<String> f = Set.of(fams);
        List<CestScenario> o = new ArrayList<>();
        for (CestScenario s : l) if (f.contains(s.family)) o.add(s);
        return o;
    }

    static String cell(double[] xs) {
        double mn = 9, mx = -9, s = 0;
        int n = 0;
        for (double x : xs) if (!Double.isNaN(x)) { mn = Math.min(mn, x); mx = Math.max(mx, x); s += x; n++; }
        if (n == 0) return "n/a";
        return String.format(Locale.ROOT, "%.0f (%.0f–%.0f)", 100 * s / n, 100 * mn, 100 * mx);
    }

    static String cellRaw(double[] xs) {
        double mn = 9e9, mx = -9e9, s = 0;
        int n = 0;
        for (double x : xs) if (!Double.isNaN(x)) { mn = Math.min(mn, x); mx = Math.max(mx, x); s += x; n++; }
        return n == 0 ? "n/a" : String.format(Locale.ROOT, "%.2f (%.2f–%.2f)", s / n, mn, mx);
    }

    interface Metric { double of(Stages s); }

    static String stageRow(String label, List<Stages> per) {
        Metric[] ms = { Stages::ptrA, Stages::ptrB, Stages::skill, Stages::op, Stages::compute, Stages::free };
        StringBuilder sb = new StringBuilder("| " + label + " |");
        for (Metric mt : ms) { double[] v = new double[per.size()]; for (int i = 0; i < v.length; i++) v[i] = mt.of(per.get(i)); sb.append(" ").append(cell(v)).append(" |"); }
        return sb.append("\n").toString();
    }

    static final String STAGE_HEAD = "| condition | argument A | argument B | structure (compétence) | opération | calcul | bout-en-bout libre |\n|---|---|---|---|---|---|---|\n";

    // ------------------------------------------------------------------------------------------------ analyse
    static void analyze() throws Exception {
        CestData data = new CestData(1, N, CestData.Regime.PHYSICAL_ONLY);           // jeux de test : identiques (graines fixes)
        List<CestScenario> temporal = scen(data.tests.get("TEMPORAL_RELWORDS"));
        List<CestScenario> physical = only(scen(data.tests.get("IID")), "EXPLICIT", "IMPLICIT_PHYS");
        List<CestScenario> physImplicit = only(physical, "IMPLICIT_PHYS");
        StringBuilder md = new StringBuilder("# Diagnostic expérimental : pourquoi le transfert physique → temporel échoue\n\n");
        md.append("Modèles : entraînés en régime PHYSICAL_ONLY (quantités physiques seulement ; ancrage sans supervision des concepts temporels), 24 epochs, n=500, graines 1–3, variantes A et C. Jeux de test et métriques d'origine inchangés. Cellules : moyenne % (min–max sur les graines). Évaluation étage par étage en forçage par la trace de référence (argument, structure, opération) ; calcul = exécuteur déterministe sous forçage ; bout-en-bout = déroulement libre.\n\n");

        Map<String, List<CestModel>> models = new LinkedHashMap<>();
        for (CestConfig.Variant v : VARIANTS) {
            List<CestModel> l = new ArrayList<>();
            for (long s : SEEDS) l.add(CestModelSerializer.load(modelFile(v, s)));
            models.put(v.name(), l);
        }

        // =============================================================== 1. étages
        md.append("## 1. Les étages séparés\n\n").append(STAGE_HEAD);
        for (Map.Entry<String, List<CestModel>> e : models.entrySet()) {
            md.append(stageRow(e.getKey() + " — quantités physiques (référence)", map(e.getValue(), m -> Stages.run(m, physical, Set.of()))));
            md.append(stageRow(e.getKey() + " — contraintes temporelles inédites", map(e.getValue(), m -> Stages.run(m, temporal, Set.of()))));
        }

        // =============================================================== 1b. nouveauté de structure vs nouveauté de jetons
        md.append("\n## 1b. Nouveauté de STRUCTURE vs nouveauté de JETONS\n\n");
        md.append("L'entraînement physique ne contient que des chaînes de 1 modificateur et AUCUN fait modificateur distracteur ; le test temporel mélange chaînes de 1 et 2 et ajoute parfois un distracteur de type modificateur. On sépare : S1 = chaîne de 1 sans distracteur modificateur (structure DÉJÀ vue), puis les structures nouvelles. « jetons physiques » = les 5 facteurs remplacés (structure inchangée).\n\n").append(STAGE_HEAD);
        Map<String, List<CestScenario>> sub = new LinkedHashMap<>();
        for (String k : List.of("S1 : chaîne 1, sans distracteur modificateur", "S2 : chaîne 1, avec distracteur modificateur", "S3 : chaîne 2, sans distracteur modificateur", "S4 : chaîne 2, avec distracteur modificateur")) sub.put(k, new ArrayList<>());
        for (CestScenario sc : temporal) {
            int nm = 0;
            for (CestFact f : sc.facts) if (ScenarioSwap.isModifier(f)) nm++;
            boolean dist = nm > sc.depth;
            String key = sc.depth == 1 ? (dist ? "S2 : chaîne 1, avec distracteur modificateur" : "S1 : chaîne 1, sans distracteur modificateur") : (dist ? "S4 : chaîne 2, avec distracteur modificateur" : "S3 : chaîne 2, sans distracteur modificateur");
            sub.get(key).add(sc);
        }
        for (Map.Entry<String, List<CestModel>> e : models.entrySet()) for (Map.Entry<String, List<CestScenario>> q : sub.entrySet()) {
            if (q.getValue().isEmpty()) continue;
            md.append(stageRow(e.getKey() + " — " + q.getKey() + " (n=" + q.getValue().size() + ") — jetons temporels", map(e.getValue(), m -> Stages.run(m, q.getValue(), Set.of()))));
            md.append(stageRow(e.getKey() + " — " + q.getKey() + " — jetons physiques", map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(q.getValue(), ScenarioSwap.FACTORS, true), Set.of()))));
        }

        // =============================================================== 2. substitutions de facteurs
        for (Map.Entry<String, List<CestModel>> e : models.entrySet()) {
            md.append("\n## 2. Substitution de facteurs — ").append(e.getKey()).append("\n\n");
            md.append("**Temporel → vocabulaire physique** (un facteur de surface remplacé à la fois ; valeurs, structure et trace inchangées). « tout » = les 5 facteurs ; « tout sauf X » = suffisance/nécessité de X.\n\n").append(STAGE_HEAD);
            md.append(stageRow("temporel (inchangé)", map(e.getValue(), m -> Stages.run(m, temporal, Set.of()))));
            for (String f : ScenarioSwap.FACTORS) md.append(stageRow("seulement " + f, map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(temporal, Set.of(f), true), Set.of()))));
            md.append(stageRow("TOUT (5 facteurs)", map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(temporal, ScenarioSwap.FACTORS, true), Set.of()))));
            for (String f : ScenarioSwap.FACTORS) {
                Set<String> all = new LinkedHashSet<>(ScenarioSwap.FACTORS);
                all.remove(f);
                md.append(stageRow("tout SAUF " + f, map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(temporal, all, true), Set.of()))));
            }
            md.append("\n**Physique → vocabulaire temporel** (même intervention en sens inverse, sur des quantités physiques que le modèle sait traiter).\n\n").append(STAGE_HEAD);
            md.append(stageRow("physique (inchangé)", map(e.getValue(), m -> Stages.run(m, physImplicit, Set.of()))));
            for (String f : ScenarioSwap.FACTORS) md.append(stageRow("seulement " + f, map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(physImplicit, Set.of(f), false), Set.of()))));
            md.append(stageRow("TOUT (5 facteurs)", map(e.getValue(), m -> Stages.run(m, ScenarioSwap.swapAll(physImplicit, ScenarioSwap.FACTORS, false), Set.of()))));
        }

        // =============================================================== 3. occlusion d'emplacements + blocs du sélecteur d'opération
        md.append("\n## 3. Sur quoi s'appuie le modèle ? (quantités physiques, domaine d'entraînement)\n\n");
        md.append("Occlusion : un emplacement (jeton neutre `<EMPTY>`) des faits modificateur ou de base. Si l'accuracy chute quand on masque le SUJET ou l'UNITÉ, le mécanisme dépend d'éléments propres au domaine.\n\n").append(STAGE_HEAD);
        CestConfig.Variant first = VARIANTS[0];
        List<CestModel> ma = models.get(first.name());
        md.append(stageRow(first + " — aucune occlusion", map(ma, m -> Stages.run(m, physImplicit, Set.of()))));
        String[] slotNames = { "sujet", "prédicat (mot de relation / HAS_VALUE)", "valeur", "unité" };
        for (int mod = 1; mod >= 0; mod--) for (int sl = 0; sl < 4; sl++) {
            final boolean isMod = mod == 1;
            final int slot = sl;
            md.append(stageRow("masque " + slotNames[sl] + " des faits " + (isMod ? "MODIFICATEUR" : "BASE"), map(ma, m -> Stages.run(m, ScenarioSwap.occludeAll(physImplicit, isMod, slot), Set.of()))));
        }
        md.append("\nBlocs d'entrée du SÉLECTEUR D'OPÉRATION mis à zéro (colonne « opération » seule significative) :\n\n").append(STAGE_HEAD);
        for (String blk : List.of("opA", "opB", "opCtx", "opSkill", "opPool"))
            md.append(stageRow("bloc " + blk + " = 0", map(ma, m -> Stages.run(m, physImplicit, Set.of(blk)))));

        // =============================================================== 4. représentations
        md.append("\n## 4. Représentations apprises (embeddings composés des faits)\n\n");
        md.append(representationSection(ma, physical, temporal));

        // =============================================================== 5. gradients / signal d'entraînement
        md.append("\n## 5. Signal d'entraînement et gradients (graine 1, variante ").append(first).append(")\n\n");
        md.append(gradientSection(ma.get(0), data));

        // =============================================================== 6. données d'entraînement
        md.append("\n## 6. Données d'entraînement\n\n");
        md.append(dataSection(data, temporal));

        // =============================================================== 7. compositionnel (régime principal)
        md.append("\n## 7. Généralisation compositionnelle (modèles du régime principal, graine 1)\n\n");
        md.append(compositionalSection());

        new File("experiments/diagnostics").mkdirs();
        Files.writeString(new File("experiments/diagnostics/transfer_diagnostic.md").toPath(), md.toString());
        System.out.println(md);
    }

    interface Fn<T> { T of(CestModel m); }

    static <T> List<T> map(List<CestModel> ms, Fn<T> f) {
        List<T> out = new ArrayList<>();
        for (CestModel m : ms) out.add(f.of(m));
        return out;
    }

    // ------------------------------------------------------------------------------------------------ section 4
    static List<double[]> embs(CestModel m, List<CestFact> facts) {
        List<double[]> out = new ArrayList<>();
        for (CestFact f : facts) { Tape.reset(); out.add(m.composer.composeNames(f.slots()).embedding.v.clone()); }
        Tape.reset();
        return out;
    }

    static String representationSection(List<CestModel> models, List<CestScenario> physical, List<CestScenario> temporal) {
        double[] domAcc = new double[models.size()], roleX = new double[models.size()], opIn = new double[models.size()], opCross = new double[models.size()];
        double[] etaDomain = new double[models.size()], etaOp = new double[models.size()], axisCos = new double[models.size()], minusSim = new double[models.size()], plusSim = new double[models.size()], offset = new double[models.size()], opAxis = new double[models.size()];
        for (int k = 0; k < models.size(); k++) {
            CestModel m = models.get(k);
            List<CestFact> pf = new ArrayList<>(), tf = new ArrayList<>();
            for (CestScenario s : physical) pf.addAll(s.facts);
            for (CestScenario s : temporal) tf.addAll(s.facts);
            List<double[]> P = embs(m, pf), T = embs(m, tf);
            // (a) séparabilité du domaine : moitié pair/impair
            List<double[]> trX = new ArrayList<>(), teX = new ArrayList<>();
            List<Integer> trY = new ArrayList<>(), teY = new ArrayList<>();
            for (int i = 0; i < P.size(); i++) { (i % 2 == 0 ? trX : teX).add(P.get(i)); (i % 2 == 0 ? trY : teY).add(1); }
            for (int i = 0; i < T.size(); i++) { (i % 2 == 0 ? trX : teX).add(T.get(i)); (i % 2 == 0 ? trY : teY).add(-1); }
            domAcc[k] = Probes.accuracy(Probes.ridge(trX, toArr(trY), 1e-2), teX, toArr(teY));
            // (b) rôle modificateur / base : appris sur le physique, testé sur le temporel
            List<double[]> rx = new ArrayList<>();
            List<Integer> ry = new ArrayList<>(), ty = new ArrayList<>();
            for (int i = 0; i < pf.size(); i++) { rx.add(P.get(i)); ry.add(ScenarioSwap.isModifier(pf.get(i)) ? 1 : -1); }
            for (int i = 0; i < tf.size(); i++) ty.add(ScenarioSwap.isModifier(tf.get(i)) ? 1 : -1);
            roleX[k] = Probes.accuracy(Probes.ridge(rx, toArr(ry), 1e-2), T, toArr(ty));
            // (c) opération ADD/SUB parmi les modificateurs : dans le domaine (moitiés) et inter-domaine
            List<double[]> pm = new ArrayList<>(), tm = new ArrayList<>();
            List<Integer> pl = new ArrayList<>(), tl = new ArrayList<>();
            for (int i = 0; i < pf.size(); i++) { Operation o = CestVocabulary.WORD_OP.get(pf.get(i).predicate); if (ScenarioSwap.isModifier(pf.get(i)) && (o == Operation.ADD || o == Operation.SUB)) { pm.add(P.get(i)); pl.add(o == Operation.ADD ? 1 : -1); } }
            for (int i = 0; i < tf.size(); i++) { Operation o = CestVocabulary.WORD_OP.get(tf.get(i).predicate); if (ScenarioSwap.isModifier(tf.get(i)) && (o == Operation.ADD || o == Operation.SUB)) { tm.add(T.get(i)); tl.add(o == Operation.ADD ? 1 : -1); } }
            List<double[]> a1 = new ArrayList<>(), a2 = new ArrayList<>();
            List<Integer> l1 = new ArrayList<>(), l2 = new ArrayList<>();
            for (int i = 0; i < pm.size(); i++) { (i % 2 == 0 ? a1 : a2).add(pm.get(i)); (i % 2 == 0 ? l1 : l2).add(pl.get(i)); }
            double[] w = Probes.ridge(a1, toArr(l1), 1e-2);
            opIn[k] = Probes.accuracy(w, a2, toArr(l2));
            opCross[k] = Probes.accuracy(Probes.ridge(pm, toArr(pl), 1e-2), tm, toArr(tl));
            // (d) variance expliquée parmi les modificateurs : domaine vs opération
            List<double[]> mm = new ArrayList<>(pm);
            mm.addAll(tm);
            int[] gDom = new int[mm.size()], gOp = new int[mm.size()];
            for (int i = 0; i < mm.size(); i++) { gDom[i] = i < pm.size() ? 0 : 1; gOp[i] = (i < pm.size() ? pl.get(i) : tl.get(i - pm.size())) > 0 ? 1 : 0; }
            etaDomain[k] = Probes.eta2(mm, gDom);
            etaOp[k] = Probes.eta2(mm, gOp);
            // (e) alignement : axe « SUB - ADD » dans chaque domaine
            List<double[]> pMinus = pick(pf, P, "REL_MINUS"), pPlus = pick(pf, P, "REL_PLUS"), tMinus = pick(tf, T, "REL_MINUS"), tPlus = pick(tf, T, "REL_PLUS");
            double[] axisP = Probes.sub(Probes.mean(pMinus), Probes.mean(pPlus)), axisT = Probes.sub(Probes.mean(tMinus), Probes.mean(tPlus));
            opAxis[k] = Probes.cos(axisP, axisT);
            minusSim[k] = Probes.cos(Probes.mean(tMinus), Probes.mean(pMinus));
            plusSim[k] = Probes.cos(Probes.mean(tMinus), Probes.mean(pPlus));
            offset[k] = Probes.norm(Probes.sub(Probes.mean(tMinus), Probes.mean(pMinus))) / (Probes.norm(axisP) + 1e-12);
            axisCos[k] = Probes.norm(axisP);
        }
        StringBuilder sb = new StringBuilder();
        sb.append("| sonde / indicateur | valeur (moyenne, min–max sur graines) | lecture |\n|---|---|---|\n");
        sb.append("| (a) le DOMAINE (physique vs temporel) est décodable linéairement depuis l'embedding d'un fait | ").append(cell(domAcc)).append(" % | proche de 100 % : le domaine domine la représentation |\n");
        sb.append("| (b) rôle « modificateur / base » : sonde apprise sur le physique, testée sur le temporel | ").append(cell(roleX)).append(" % | la structure relationnelle se transfère-t-elle ? |\n");
        sb.append("| (c1) opération ADD/SUB décodable, DANS le domaine physique (hors échantillon) | ").append(cell(opIn)).append(" % | |\n");
        sb.append("| (c2) la même sonde appliquée aux faits TEMPORELS | ").append(cell(opCross)).append(" % | 50 % = aucun transfert |\n");
        sb.append("| (d1) variance des embeddings de modificateurs expliquée par le DOMAINE (eta²) | ").append(cellRaw(etaDomain)).append(" | |\n");
        sb.append("| (d2) … expliquée par l'OPÉRATION (eta²) | ").append(cellRaw(etaOp)).append(" | |\n");
        sb.append("| (e1) cos(axe « REL_MINUS − REL_PLUS » physique, même axe temporel) | ").append(cellRaw(opAxis)).append(" | 1 = axe d'opération partagé entre domaines |\n");
        sb.append("| (e2) cos(REL_MINUS temporel, REL_MINUS physique) | ").append(cellRaw(minusSim)).append(" | |\n");
        sb.append("| (e3) cos(REL_MINUS temporel, REL_PLUS physique) | ").append(cellRaw(plusSim)).append(" | si e2 ≈ e3, l'embedding temporel n'est pas aligné sur le sens de l'opération |\n");
        sb.append("| (e4) décalage de domaine / amplitude de l'axe d'opération | ").append(cellRaw(offset)).append(" | >1 : le domaine déplace l'embedding plus que l'opération |\n");
        return sb.toString();
    }

    static List<double[]> pick(List<CestFact> facts, List<double[]> E, String pred) {
        List<double[]> o = new ArrayList<>();
        for (int i = 0; i < facts.size(); i++) if (facts.get(i).predicate.equals(pred)) o.add(E.get(i));
        return o.isEmpty() ? List.of(new double[E.get(0).length]) : o;
    }

    static int[] toArr(List<Integer> l) { int[] a = new int[l.size()]; for (int i = 0; i < a.length; i++) a[i] = l.get(i); return a; }

    // ------------------------------------------------------------------------------------------------ section 5
    static Map<String, List<String>> groups() {
        Map<String, List<String>> g = new LinkedHashMap<>();
        List<String> ops = new ArrayList<>(CestVocabulary.RELATION_WORDS);
        ops.addAll(CestVocabulary.OPERATOR_WORDS);
        g.put("mots d'opération/relation (partagés)", ops);
        g.put("unités PHYSIQUES (OBJETS, KG, EUROS)", List.of("UNIT_OBJETS", "UNIT_KG", "UNIT_EUROS"));
        g.put("unités TEMPORELLES (HEURES, HEURE_ABS, MINUTES)", List.of("UNIT_HEURES", "UNIT_HEURE_ABS", "UNIT_MINUTES"));
        List<String> sp = new ArrayList<>(CestVocabulary.PHYS_TRAIN.keySet());
        sp.addAll(List.of("AJUSTEMENT", "EXPR"));
        g.put("sujets PHYSIQUES (+ AJUSTEMENT, EXPR)", sp);
        List<String> st = new ArrayList<>(CestVocabulary.EVENTS_TRAIN);
        st.addAll(CestVocabulary.ROLES_TRAIN);
        g.put("sujets TEMPORELS (événements, rôles)", st);
        g.put("objectifs vus (COMPUTE, COMPARE, LOCATE, IDENTIFY)", List.of("GOAL_COMPUTE", "GOAL_COMPARE", "GOAL_LOCATE", "GOAL_IDENTIFY"));
        g.put("objectif temporel GOAL_ARRIVAL_TIME", List.of("GOAL_ARRIVAL_TIME"));
        g.put("domaines physiques", List.of("GESTION_STOCK", "COURSES", "CUISINE", "ATELIER"));
        g.put("domaine temporel ORGANISER_VOYAGE", List.of("ORGANISER_VOYAGE"));
        g.put("prédicat AT_TIME (temporel)", List.of("AT_TIME"));
        g.put("prédicat HAS_VALUE (physique)", List.of("HAS_VALUE"));
        return g;
    }

    static String gradientSection(CestModel m, CestData data) {
        CestModel init = new CestModel(m.cfg);                         // même graine => mêmes poids initiaux
        Param E = find(m.ps, "enc.concept.E"), E0 = find(init.ps, "enc.concept.E");
        CestReasoner rr = new CestReasoner(m);
        // gradient de la perte de RAISONNEMENT (sessions d'entraînement physiques) puis de la perte d'ANCRAGE (exposition temporelle)
        m.ps.zeroGrad();
        int n = Math.min(150, data.train.size());
        for (int i = 0; i < n; i++) { Tape.reset(); Tape.backward(CestReasoner.sessionLoss(rr.runSession(data.train.get(i), CestReasoner.Mode.TRAIN, true, false))); }
        double[] gReason = E.g.clone();
        Map<String, Double> moduleShare = new TreeMap<>();
        double tot = 0;
        for (Param p : m.ps.all()) { double s = 0; for (double x : p.g) s += Math.abs(x); String k = p.name.split("\\.")[0]; moduleShare.merge(k, s, Double::sum); tot += s; }
        m.ps.zeroGrad();
        int ne = Math.min(60, data.exposure.size());
        for (int i = 0; i < ne; i++) { Tape.reset(); Tape.backward(rr.groundingLoss(data.exposure.get(i))); }
        double[] gGround = E.g.clone();
        m.ps.zeroGrad();
        Tape.reset();
        StringBuilder sb = new StringBuilder("Par groupe de jetons : norme moyenne du gradient de la table d'embeddings de concepts (par ligne), sur " + n + " sessions de RAISONNEMENT physique, puis sur " + ne + " épisodes d'ANCRAGE temporel ; déplacement des lignes depuis l'initialisation.\n\n");
        sb.append("| groupe de jetons | gradient (perte de raisonnement) | gradient (ancrage seul) | déplacement depuis l'init |\n|---|---|---|---|\n");
        ConceptEncoder enc = m.encoder;
        for (Map.Entry<String, List<String>> g : groups().entrySet()) {
            double gr = 0, gg = 0, dp = 0;
            int c = 0;
            for (String name : g.getValue()) {
                if (!enc.has(name)) continue;
                int i = enc.index(name);
                double a = 0, b = 0, d = 0;
                for (int j = 0; j < E.c; j++) { a += gReason[i * E.c + j] * gReason[i * E.c + j]; b += gGround[i * E.c + j] * gGround[i * E.c + j]; double x = E.v[i * E.c + j] - E0.v[i * E.c + j]; d += x * x; }
                gr += Math.sqrt(a); gg += Math.sqrt(b); dp += Math.sqrt(d);
                c++;
            }
            sb.append(String.format(Locale.ROOT, "| %s | %.3g | %.3g | %.3g |\n", g.getKey(), gr / c, gg / c, dp / c));
        }
        sb.append("\nPart du gradient total (|g|) par module pendant l'entraînement au raisonnement physique :\n\n| module | part |\n|---|---|\n");
        for (Map.Entry<String, Double> e : moduleShare.entrySet()) sb.append(String.format(Locale.ROOT, "| %s | %.1f %% |\n", e.getKey(), 100 * e.getValue() / tot));
        return sb.toString();
    }

    static Param find(ParamStore ps, String name) {
        for (Param p : ps.all()) if (p.name.equals(name)) return p;
        throw new IllegalStateException(name);
    }

    // ------------------------------------------------------------------------------------------------ section 6
    static String dataSection(CestData data, List<CestScenario> temporal) {
        Map<String, Integer> reasoning = new HashMap<>(), grounding = new HashMap<>();
        int mods = 0, modsCue = 0, facts = 0, lenSum = 0, eps = 0;
        Map<Integer, Integer> chain = new TreeMap<>();
        for (CestSession s : data.train) for (CestScenario e : s.episodes) {
            eps++;
            chain.merge(e.depth, 1, Integer::sum);
            for (CestFact f : e.facts) {
                facts++;
                for (String t : f.slots()) reasoning.merge(t, 1, Integer::sum);
                if (ScenarioSwap.isModifier(f)) { mods++; if (f.subject.equals("AJUSTEMENT") || f.subject.equals("EXPR")) modsCue++; }
            }
            for (String t : List.of(e.goalConcept, e.goalSubject, e.domain)) reasoning.merge(t, 1, Integer::sum);
        }
        for (CestScenario e : data.exposure) for (CestFact f : e.facts) for (String t : f.slots()) grounding.merge(t, 1, Integer::sum);
        Set<String> tokens = new TreeSet<>();
        Map<String, String> kind = new HashMap<>();
        for (CestScenario e : temporal) {
            for (CestFact f : e.facts) { String[] k = { "sujet", "prédicat", "valeur", "unité" }; for (int i = 0; i < 4; i++) { tokens.add(f.slots().get(i)); kind.put(f.slots().get(i), k[i]); } }
            for (String t : List.of(e.goalConcept, e.domain)) { tokens.add(t); kind.put(t, t.startsWith("GOAL") ? "objectif" : "domaine"); }
        }
        Map<String, int[]> bySlot = new TreeMap<>();
        for (String t : tokens) {
            int[] c = bySlot.computeIfAbsent(kind.get(t), k -> new int[4]);
            c[0]++;
            if (reasoning.getOrDefault(t, 0) > 0) c[1]++;
            else if (grounding.getOrDefault(t, 0) > 0) c[2]++;
            else c[3]++;
        }
        StringBuilder sb = new StringBuilder("Jetons distincts des épisodes de test temporels, par emplacement : vus dans le RAISONNEMENT d'entraînement / vus seulement dans l'ANCRAGE / jamais vus.\n\n| emplacement | jetons distincts | vus (raisonnement) | ancrage seul | jamais vus |\n|---|---|---|---|---|\n");
        for (Map.Entry<String, int[]> e : bySlot.entrySet()) sb.append(String.format("| %s | %d | %d | %d | %d |\n", e.getKey(), e.getValue()[0], e.getValue()[1], e.getValue()[2], e.getValue()[3]));
        sb.append(String.format(Locale.ROOT, "\nEntraînement physique : %d épisodes, %d faits ; profondeurs de chaîne : %s.\n", eps, facts, chain));
        sb.append(String.format(Locale.ROOT, "**Raccourci confondu** : %.1f %% des faits « modificateur » (ceux qui portent un mot d'opération) ont pour sujet AJUSTEMENT ou EXPR ; et ces sujets ne désignent QUE des modificateurs. Le sujet est donc un indice parfaitement corrélé au rôle, au même titre que le prédicat.\n", 100.0 * modsCue / Math.max(1, mods)));
        return sb.toString();
    }

    // ------------------------------------------------------------------------------------------------ section 7
    static String compositionalSection() throws Exception {
        StringBuilder sb = new StringBuilder();
        CestData data = new CestData(1, 300, CestData.Regime.MAIN);
        List<CestScenario> comp = scen(data.tests.get("COMPOSITIONAL"));
        Map<String, List<CestScenario>> parts = new LinkedHashMap<>();
        parts.put("physique, chaîne de 2 (jamais vue : entraînement = chaînes de 1)", new ArrayList<>());
        parts.put("physique, chaîne de 3", new ArrayList<>());
        parts.put("temporel, chaîne de 3 (entraînement = 1 ou 2)", new ArrayList<>());
        for (CestScenario s : comp) {
            if (s.family.equals("IMPLICIT_TEMP")) parts.get("temporel, chaîne de 3 (entraînement = 1 ou 2)").add(s);
            else parts.get(s.depth == 2 ? "physique, chaîne de 2 (jamais vue : entraînement = chaînes de 1)" : "physique, chaîne de 3").add(s);
        }
        sb.append("Modèles du régime principal (graine 1). Précision par étage ; « nb de pas juste » = le déroulement libre fait exactement le bon nombre de pas.\n\n");
        sb.append("| modèle / sous-ensemble | n | argument A | argument B | structure (compétence) | opération | calcul | libre | nb de pas juste |\n|---|---|---|---|---|---|---|---|---|\n");
        for (CestConfig.Variant v : VARIANTS) {
            File f = new File("experiments/models/cest_" + v + ".json");
            if (!f.exists()) continue;
            CestModel m = CestModelSerializer.load(f);
            for (Map.Entry<String, List<CestScenario>> p : parts.entrySet()) {
                if (p.getValue().isEmpty()) continue;
                Stages st = Stages.run(m, p.getValue(), Set.of());
                sb.append(String.format(Locale.ROOT, "| %s — %s | %d | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f | %.0f |\n", v, p.getKey(), st.episodes, 100 * st.ptrA(), 100 * st.ptrB(), 100 * st.skill(), 100 * st.op(), 100 * st.compute(), 100 * st.free(), 100 * st.stepCount()));
            }
            Stages all = Stages.run(m, comp, Set.of());
            sb.append("\nPrécision PAR INDICE DE PAS (forçage ; ").append(v).append(", tout le jeu compositionnel) : ");
            for (int t = 0; t < 5; t++) if (all.byStep[t][0] > 0) sb.append(String.format(Locale.ROOT, "pas %d (n=%d) A %.0f / B %.0f / compétence %.0f / op %.0f ; ", t + 1, all.byStep[t][0], 100 * all.stepAcc(t, 2), 100 * all.stepAcc(t, 3), 100 * all.stepAcc(t, 1), 100 * all.stepAcc(t, 4)));
            sb.append("\n\n");
        }
        return sb.toString();
    }
}
