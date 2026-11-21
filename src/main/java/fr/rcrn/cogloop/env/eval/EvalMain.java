package fr.rcrn.cogloop.env.eval;

import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.*;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import java.util.function.Supplier;

/**
 * Pilote d'evaluation des controles (a)-(c). Commandes :
 *   calibrate  : grille (taille x marge) sur la VALIDATION uniquement ; ecrit results/calibration.csv et results/chosen.properties
 *   evaluate   : controles sur validation (dans la distribution + echelle calibree) et TEST, avec les parametres choisis
 * Sorties dans experiments/cogloop/env/results/. Lancer sous : flock -w 43200 /tmp/deepnet-heavy.lock java -Xmx6g ...
 */
public final class EvalMain {
    static final Path OUT = Paths.get("experiments/cogloop/env/results");
    static final int N_CAL = 40, N_VAL_ID = 60, N_TRAIN = 200, N_TEST = 100, SEEDS_RANDOM = 5, B_REF = 300;
    static final int[] BUDGETS = {100, 300, 1000, 5000};
    static final int B_INF = 300_000;

    static Map<String, Supplier<Agent>> controls(boolean withBudgets) {
        Map<String, Supplier<Agent>> m = new LinkedHashMap<>();
        m.put("RANDOM_VALID", RandomValidAgent::new);
        m.put("RANDOM_FOCUSED", RandomFocusedAgent::new);
        m.put("GREEDY_LOCAL", GreedyAgent::new);
        if (withBudgets) { for (int b : BUDGETS) m.put("SEARCH_B" + b, () -> new SearchAgent(b)); m.put("SEARCH_B" + B_INF, () -> new SearchAgent(B_INF)); }
        else m.put("SEARCH_B" + B_REF, () -> new SearchAgent(B_REF));
        return m;
    }
    static int seedsFor(String name) { return name.startsWith("RANDOM") ? SEEDS_RANDOM : 1; }

    public static void main(String[] args) throws Exception {
        Files.createDirectories(OUT);
        String cmd = args.length > 0 ? args[0] : "calibrate";
        if (cmd.equals("calibrate")) calibrate();
        else if (cmd.equals("evaluate")) evaluate();
        else throw new IllegalArgumentException(cmd);
    }

    record Cell(int tier, double slack, Map<String, Evaluation.Agg> agg) {}

    static void calibrate() throws IOException {
        Set<Long> trSig = new HashSet<>(), vSig = new HashSet<>();
        Datasets.train(N_TRAIN, 0.1, trSig);
        Datasets.validationId(N_VAL_ID, 0.1, trSig, vSig);
        List<Cell> cells = new ArrayList<>();
        StringBuilder csv = new StringBuilder("tier;slack;" + Evaluation.header() + "\n");
        for (int tier : Datasets.CAL_TIERS) {
            long t0 = System.currentTimeMillis();
            List<Instance> base = Datasets.validationCal(tier, N_CAL, 0.1, trSig, vSig);
            System.out.printf("tier %d genere (%d instances, %d s)%n", tier, base.size(), (System.currentTimeMillis() - t0) / 1000);
            for (double slack : Datasets.CAL_SLACKS) {
                List<Instance> inst = new ArrayList<>();
                for (Instance in : base) inst.add(Generator.withSlack(in, slack));
                Map<String, Evaluation.Agg> agg = new LinkedHashMap<>();
                for (var e : controls(false).entrySet()) {
                    List<Evaluation.Run> runs = Evaluation.run(inst, e.getValue(), seedsFor(e.getKey()), 3, Renderer.Paraphrases.TRAIN);
                    Evaluation.Agg a = Evaluation.aggregate("CAL_t" + tier + "_s" + slack + "_" + e.getKey(), runs, seedsFor(e.getKey()));
                    agg.put(e.getKey(), a);
                    csv.append(tier).append(';').append(slack).append(';').append(Evaluation.csv(a)).append('\n');
                }
                cells.add(new Cell(tier, slack, agg));
                System.out.printf("  slack %.2f : RV=%.2f RF=%.2f GR=%.2f SB%d=%.2f%n", slack, agg.get("RANDOM_VALID").rate(), agg.get("RANDOM_FOCUSED").rate(),
                        agg.get("GREEDY_LOCAL").rate(), B_REF, agg.get("SEARCH_B" + B_REF).rate());
            }
        }
        Files.writeString(OUT.resolve("calibration.csv"), csv.toString());
        Cell chosen = choose(cells);
        int level = level(chosen);
        String props = "testN=" + chosen.tier() + "\nslack=" + chosen.slack() + "\nlevel=" + level + "\n";
        Files.writeString(OUT.resolve("chosen.properties"), props);
        System.out.println("CHOISI : " + props.replace('\n', ' '));
    }

    static boolean inBand(double r) { return r >= 0.05 && r <= 0.95; }
    static boolean strict(Evaluation.Agg a) { return a.successes() > 0 && a.successes() < a.n(); }
    /** 1 = RANDOM_FOCUSED non plafonne (0<taux<100) ET GREEDY, SEARCH_B300 dans [5,95] ; 2 = GREEDY et SEARCH_B300 dans [5,95] ; 3 = aucun. */
    static int level(Cell c) {
        boolean gs = inBand(c.agg().get("GREEDY_LOCAL").rate()) && inBand(c.agg().get("SEARCH_B" + B_REF).rate());
        if (gs && strict(c.agg().get("RANDOM_FOCUSED"))) return 1;
        return gs ? 2 : 3;
    }
    static Cell choose(List<Cell> cells) {
        for (int lv = 1; lv <= 2; lv++) {
            Cell best = null;
            for (Cell c : cells) if (level(c) == lv) {
                if (best == null || c.tier() > best.tier() || (c.tier() == best.tier() && c.slack() < best.slack())) best = c;
            }
            if (best != null) return best;
        }
        Cell best = null; double bd = 9;
        for (Cell c : cells) {
            double d = Math.max(Math.abs(c.agg().get("GREEDY_LOCAL").rate() - 0.5), Math.abs(c.agg().get("SEARCH_B" + B_REF).rate() - 0.5));
            if (d < bd) { bd = d; best = c; }
        }
        return best;
    }

    static Properties chosen() throws IOException {
        Properties p = new Properties();
        p.load(Files.newBufferedReader(OUT.resolve("chosen.properties")));
        return p;
    }

    /** Construit tous les jeux avec les parametres choisis et verifie la disjonction. */
    public static Map<String, List<Instance>> buildSets(int n, double slack) {
        Set<Long> trSig = new HashSet<>(), vSig = new HashSet<>();
        List<Instance> train = Datasets.train(N_TRAIN, slack, trSig);
        List<Instance> valId = Datasets.validationId(N_VAL_ID, slack, trSig, vSig);
        List<Instance> cal = Datasets.validationCal(n, N_CAL, slack, trSig, vSig);
        Set<Long> forb = new HashSet<>(trSig); forb.addAll(vSig);
        List<Instance> test = Datasets.test(N_TEST, n, slack, forb);
        Map<String, List<Instance>> m = new LinkedHashMap<>();
        m.put("TRAIN", train); m.put("VAL_ID", valId); m.put("VAL_CAL", cal); m.put("TEST", test);
        Set<Long> all = new HashSet<>(); int total = 0;
        for (var l : m.values()) for (Instance i : l) { all.add(i.signature); total++; }
        if (all.size() != total) throw new IllegalStateException("signatures non disjointes");
        return m;
    }

    static boolean novelForm(Instance i) { return i.family == Family.LATTICE || i.family == Family.SKIP; }

    static void evaluate() throws IOException {
        Properties p = chosen();
        int n = Integer.parseInt(p.getProperty("testN")); double slack = Double.parseDouble(p.getProperty("slack"));
        Map<String, List<Instance>> sets = buildSets(n, slack);
        StringBuilder man = new StringBuilder("jeu;n;familles;nNeeded_min;nNeeded_max;taches_min;taches_max;optimum_moy;marge;profils\n");
        for (var e : sets.entrySet()) {
            List<Instance> l = e.getValue();
            Map<Family, Integer> fam = new TreeMap<>(); Map<String, Integer> prof = new TreeMap<>();
            l.forEach(i -> { fam.merge(i.family, 1, Integer::sum); prof.merge(i.profile, 1, Integer::sum); });
            man.append(String.format(Locale.ROOT, "%s;%d;%s;%d;%d;%d;%d;%.2f;%.2f;%s%n", e.getKey(), l.size(), fam,
                l.stream().mapToInt(i -> i.nNeeded).min().getAsInt(), l.stream().mapToInt(i -> i.nNeeded).max().getAsInt(),
                l.stream().mapToInt(i -> i.statement().tasks().size()).min().getAsInt(), l.stream().mapToInt(i -> i.statement().tasks().size()).max().getAsInt(),
                l.stream().mapToDouble(i -> i.optimum).average().getAsDouble(), slack, prof));
        }
        Files.writeString(OUT.resolve("datasets_manifest.csv"), man.toString());
        StringBuilder csv = new StringBuilder("jeu;groupe;" + Evaluation.header() + "\n");
        StringBuilder raw = new StringBuilder("jeu;agent;instance;famille;nNeeded;graine;statut;succes;fin;optimum;echeance;actions;evals;rejets;interruption;chgt_but\n");
        for (String set : List.of("VAL_ID", "VAL_CAL", "TEST")) {
            List<Instance> inst = sets.get(set);
            for (var e : controls(true).entrySet()) {
                int seeds = seedsFor(e.getKey());
                long t0 = System.currentTimeMillis();
                List<Evaluation.Run> runs = Evaluation.run(inst, e.getValue(), seeds, 3, Renderer.Paraphrases.TRAIN);
                Map<String, List<Evaluation.Run>> groups = new LinkedHashMap<>();
                groups.put("ALL", runs);
                if (set.equals("TEST")) {
                    groups.put("TAILLE(formes connues)", runs.stream().filter(r -> !novelForm(r.instance())).toList());
                    groups.put("FORME(inedite)", runs.stream().filter(r -> novelForm(r.instance())).toList());
                }
                for (var g : groups.entrySet()) csv.append(set).append(';').append(g.getKey()).append(';').append(Evaluation.csv(Evaluation.aggregate(e.getKey(), g.getValue(), seeds))).append('\n');
                for (Evaluation.Run r : runs) {
                    EpisodeResult x = r.result();
                    raw.append(String.join(";", set, e.getKey(), r.instance().id, r.instance().family.name(), "" + r.instance().nNeeded, "" + x.agentSeed(), x.status(), "" + x.success(),
                        "" + x.finishTime(), "" + r.instance().optimum, "" + x.deadline(), "" + x.actionCost(), "" + x.evaluations(), "" + x.rejected(), "" + x.hasInterruption(), "" + x.hasGoalChange())).append('\n');
                }
                Evaluation.Agg a = Evaluation.aggregate(e.getKey(), runs, seeds);
                System.out.printf("%s %-16s n=%d succes=%.3f [%.3f,%.3f] actions=%.1f evals=%.0f rejets=%.2f (%d s)%n", set, e.getKey(), a.n(), a.rate(), a.lo(), a.hi(), a.meanActions(), a.meanEvals(), a.meanRejected(), (System.currentTimeMillis() - t0) / 1000);
            }
        }
        Files.writeString(OUT.resolve("controls_summary.csv"), csv.toString());
        Files.writeString(OUT.resolve("controls_runs.csv"), raw.toString());
    }
}
