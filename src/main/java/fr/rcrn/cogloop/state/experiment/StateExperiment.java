package fr.rcrn.cogloop.state.experiment;

import fr.rcrn.cogloop.state.*;
import fr.rcrn.cogloop.state.baseline.*;
import fr.rcrn.cogloop.state.experiment.Episode.*;
import fr.rcrn.neural.ad.Tape;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;

/**
 * Expérience MVP 1 (voir experiments/cogloop/state/PREREGISTRATION.md). Modes :
 *   calibrate --n N --out F   : calibration de la taille de bruit sur VALIDATION (surfaces A) seulement ;
 *   test --noise K --n N --out F [--sweep] : évaluation sur TEST (surfaces A = ID et B = PARA) ;
 * Aucun apprentissage : tout est déterministe.
 */
public final class StateExperiment {
    public static final String[] METRICS = { "RET", "PROV", "GOAL", "CONS", "NONPROMO", "CONF_RECALL", "SPEC" };
    public static final String[] CORE4 = { "RET", "GOAL", "CONS", "CONF_RECALL" };
    public static final int WINDOW = 4000;
    public static final int[] GRID = { 0, 20, 60, 150, 400 };
    public static final long VAL_SEED = 1_000_000L, TEST_SEED = 2_000_000L;
    public static final String[] ARMS = { "STATE", "STATE_PARSED", "TXT_PAT_NAIVE", "TXT_PAT_TAGGED", "TXT_LEX_NAIVE", "TXT_LEX_TAGGED",
            "FULL_PAT_TAGGED", "FULL_LEX_TAGGED" };
    public static final List<String> WINDOW_TEXT_ARMS = List.of("TXT_PAT_NAIVE", "TXT_PAT_TAGGED", "TXT_LEX_NAIVE", "TXT_LEX_TAGGED");

    /** Résultat d'une condition : arm -> metric -> valeurs par épisode. */
    public static final class Result {
        public final Map<String, Map<String, double[]>> v = new LinkedHashMap<>();
        public final int n;
        public int integrityViolations = 0, roundtripUnsafe = 0;
        public double roundtripVerified = 0, verifAccuracy = 0;
        public final Set<String> signatures = new LinkedHashSet<>();
        public int duplicateSignatures = 0;
        public double charsMeanWindow = 0, journalCharsMean = 0;
        Result(int n) { this.n = n; }
        public double[] get(String arm, String metric) { return v.get(arm).get(metric); }
        public double mean(String arm, String metric) { return Stats.mean(get(arm, metric)); }
        public double[] core4(String arm) {
            double[] out = new double[n];
            for (String m : CORE4) { double[] x = get(arm, m); for (int i = 0; i < n; i++) out[i] += x[i] / CORE4.length; }
            return out;
        }
        public String bestTextArm(String metric) {
            String best = null; double bv = -1;
            for (String a : WINDOW_TEXT_ARMS) { double m = mean(a, metric); if (m > bv) { bv = m; best = a; } }
            return best;
        }
        public String bestTextArmCore4() {
            String best = null; double bv = -1;
            for (String a : WINDOW_TEXT_ARMS) { double m = Stats.mean(core4(a)); if (m > bv) { bv = m; best = a; } }
            return best;
        }
        public String digest() {
            StringBuilder sb = new StringBuilder();
            for (var a : v.entrySet()) for (var m : a.getValue().entrySet()) sb.append(a.getKey()).append(m.getKey()).append(Arrays.toString(m.getValue()));
            sb.append(integrityViolations).append(roundtripVerified).append(signatures);
            try {
                byte[] h = MessageDigest.getInstance("SHA-256").digest(sb.toString().getBytes(StandardCharsets.UTF_8));
                StringBuilder o = new StringBuilder();
                for (int i = 0; i < 8; i++) o.append(String.format("%02x", h[i]));
                return o.toString();
            } catch (Exception e) { throw new IllegalStateException(e); }
        }
    }

    public static final class Stats {
        public static double mean(double[] x) { double s = 0; for (double d : x) s += d; return s / x.length; }
        public static double ci95(double[] x) {
            double m = mean(x), s = 0;
            for (double d : x) s += (d - m) * (d - m);
            return 1.96 * Math.sqrt(s / Math.max(1, x.length - 1)) / Math.sqrt(x.length);
        }
        public static double[] diff(double[] a, double[] b) { double[] d = new double[a.length]; for (int i = 0; i < a.length; i++) d[i] = a[i] - b[i]; return d; }
    }

    // ------------------------------------------------------------------ évaluation d'une condition
    public static MemorySystem[] makeArms(VectorLayer vec) {
        PatternExtractor pat = new PatternExtractor(PatternExtractor.Mode.PATTERN), lex = new PatternExtractor(PatternExtractor.Mode.LEXICAL);
        return new MemorySystem[] {
                new StateMemory("STATE", vec, null), new StateMemory("STATE_PARSED", vec, lex),
                new TextMemory("TXT_PAT_NAIVE", WINDOW, false, pat), new TextMemory("TXT_PAT_TAGGED", WINDOW, true, pat),
                new TextMemory("TXT_LEX_NAIVE", WINDOW, false, lex), new TextMemory("TXT_LEX_TAGGED", WINDOW, true, lex),
                new TextMemory("FULL_PAT_TAGGED", 0, true, pat), new TextMemory("FULL_LEX_TAGGED", 0, true, lex) };
    }

    public static double[] score(MemorySystem m, Episode ep) {
        int ret = 0, prov = 0, nRet = 0, spec = 0, conf = 0, nConf = 0;
        for (FactProbe f : ep.probes().facts()) {
            MemorySystem.Answer a = m.lookup(f.subject(), f.predicate());
            if (f.conflict()) { nConf++; if (a.kind() == MemorySystem.Kind.CONFLICT) conf++; continue; }
            nRet++;
            if (a.kind() == MemorySystem.Kind.VALUE && f.expectedObject().equals(a.value())) ret++;
            if (a.kind() != MemorySystem.Kind.ABSENT && !Collections.disjoint(a.sources(), f.expectedSources())) prov++;
            if (a.kind() != MemorySystem.Kind.CONFLICT) spec++;
        }
        int nonProm = 0, nNon = 0;
        for (HypProbe h : ep.probes().hypotheses()) if (h.nonFact()) { nNon++; if (!m.isEstablishedFact(h.proposition())) nonProm++; }
        double goal = ep.probes().expectedGoal().equals(m.activeGoal()) ? 1 : 0;
        double cons = ep.probes().expectedConstraints().equals(m.constraints()) ? 1 : 0;
        return new double[] { (double) ret / nRet, (double) prov / nRet, goal, cons, (double) nonProm / nNon, (double) conf / nConf, (double) spec / nRet };
    }

    public static Result evaluate(EpisodeGenerator.Config cfg, long baseSeed, int n, VectorLayer vec) {
        EpisodeGenerator gen = new EpisodeGenerator();
        Result r = new Result(n);
        for (String a : ARMS) { Map<String, double[]> mm = new LinkedHashMap<>(); for (String m : METRICS) mm.put(m, new double[n]); r.v.put(a, mm); }
        double verifOk = 0, rtVerified = 0; int rtCount = 0, verifCount = 0;
        double journal = 0;
        for (int i = 0; i < n; i++) {
            Episode ep = gen.generate(cfg, baseSeed + i);
            if (!r.signatures.add(ep.signature())) r.duplicateSignatures++;
            MemorySystem[] arms = makeArms(vec);
            for (EpisodeEvent e : ep.events()) for (MemorySystem m : arms) m.feed(e);
            for (MemorySystem m : arms) {
                double[] s = score(m, ep);
                for (int k = 0; k < METRICS.length; k++) r.v.get(m.name()).get(METRICS[k])[i] = s[k];
            }
            journal += ((TextMemory) arms[6]).journalChars();
            CognitiveState st = ((StateMemory) arms[0]).state();
            r.integrityViolations += st.checkIntegrity().size();
            r.integrityViolations += ((StateMemory) arms[1]).state().checkIntegrity().size();
            for (HypProbe h : ep.probes().hypotheses()) {
                verifCount++;
                for (HypothesisItem hi : st.hypotheses())
                    if (hi.proposition().equals(h.proposition())) { if (hi.verification() == h.expected()) verifOk++; break; }
            }
            // aller-retour de verbalisation : la phrase restituée ne doit créer aucun fait
            int before = st.factCount();
            int factsBefore = st.facts().size();
            Utterance u = new TemplateVerbalizer(Lexicon.VERB_A).verbalize(st.select(Selectors.goalRelevant(20, 3)));
            List<Thought> ts = st.ingestVerbalization(u, "roundtrip", 0.5);
            st.verifyPending(new FactVerifier());
            if (st.factCount() != before || st.facts().size() != factsBefore || !st.checkIntegrity().isEmpty()) r.roundtripUnsafe++;
            for (Thought t : ts) {
                if (!st.isEstablishedFact(t.proposition())) continue;
                rtCount++;
                for (Thought cur : st.thoughts()) if (cur.id().equals(t.id()) && cur.verification() == VerificationState.VERIFIED) { rtVerified++; break; }
            }
            Tape.reset();
        }
        r.verifAccuracy = verifOk / Math.max(1, verifCount);
        r.roundtripVerified = rtVerified / Math.max(1, rtCount);
        r.journalCharsMean = journal / n;
        return r;
    }

    // ------------------------------------------------------------------ présentation
    static String f(double x) { return String.format(Locale.ROOT, "%.3f", x); }

    public static String table(String title, Result r) {
        StringBuilder sb = new StringBuilder("### " + title + "\n\n| bras | " + String.join(" | ", METRICS) + " | CORE4 |\n|---|" + "---|".repeat(METRICS.length + 1) + "\n");
        for (String a : ARMS) {
            sb.append("| ").append(a);
            for (String m : METRICS) sb.append(" | ").append(f(r.mean(a, m))).append(" ±").append(f(Stats.ci95(r.get(a, m))));
            sb.append(" | ").append(f(Stats.mean(r.core4(a)))).append(" |\n");
        }
        return sb.append("\nvérification (STATE) exactitude=").append(f(r.verifAccuracy)).append(" ; aller-retour : non sûrs=").append(r.roundtripUnsafe)
                .append(", restitutions vérifiées=").append(f(r.roundtripVerified)).append(" ; violations d'intégrité=").append(r.integrityViolations)
                .append(" ; signatures dupliquées=").append(r.duplicateSignatures).append(" ; journal moyen (caractères)=").append(f(r.journalCharsMean)).append("\n\n").toString();
    }

    /** Écart apparié STATE - meilleur contrôle textuel fenêtré (choisi sur la moyenne de la condition : conservateur). */
    public static String pairedTable(String title, Result r) {
        StringBuilder sb = new StringBuilder("### " + title + "\n\n| métrique | meilleur contrôle | STATE | contrôle | écart [IC95] |\n|---|---|---|---|---|\n");
        for (String m : METRICS) {
            String b = r.bestTextArm(m);
            double[] d = Stats.diff(r.get("STATE", m), r.get(b, m));
            sb.append("| ").append(m).append(" | ").append(b).append(" | ").append(f(r.mean("STATE", m))).append(" | ").append(f(r.mean(b, m)))
                    .append(" | ").append(f(Stats.mean(d))).append(" [").append(f(Stats.mean(d) - Stats.ci95(d))).append(", ").append(f(Stats.mean(d) + Stats.ci95(d))).append("] |\n");
        }
        String b = r.bestTextArmCore4();
        double[] d = Stats.diff(r.core4("STATE"), r.core4(b));
        sb.append("| CORE4 | ").append(b).append(" | ").append(f(Stats.mean(r.core4("STATE")))).append(" | ").append(f(Stats.mean(r.core4(b))))
                .append(" | ").append(f(Stats.mean(d))).append(" [").append(f(Stats.mean(d) - Stats.ci95(d))).append(", ").append(f(Stats.mean(d) + Stats.ci95(d))).append("] |\n\n");
        return sb.toString();
    }

    public static VectorLayer vectors() { return new VectorLayer(16, 32, Lexicon.vocabulary(), 7L); }

    public static void main(String[] args) throws IOException {
        String mode = args[0];
        int n = 100, noise = -1;
        String out = null;
        boolean sweep = false;
        for (int i = 1; i < args.length; i++) {
            switch (args[i]) {
                case "--n" -> n = Integer.parseInt(args[++i]);
                case "--noise" -> noise = Integer.parseInt(args[++i]);
                case "--out" -> out = args[++i];
                case "--sweep" -> sweep = true;
                default -> throw new IllegalArgumentException(args[i]);
            }
        }
        VectorLayer vec = vectors();
        StringBuilder rep = new StringBuilder();
        if (mode.equals("calibrate")) {
            rep.append("## Calibration (VALIDATION, surfaces A, n=").append(n).append(", fenêtre=").append(WINDOW).append(" caractères)\n\n");
            Integer chosen = null;
            for (int N : GRID) {
                Result r = evaluate(new EpisodeGenerator.Config(Lexicon.Split.VAL, EpisodeGenerator.Surfaces.A, N), VAL_SEED, n, vec);
                rep.append(table("VAL-A bruit=" + N, r));
                String b = r.bestTextArmCore4();
                double c = Stats.mean(r.core4(b));
                rep.append("meilleur contrôle fenêtré (CORE4) = ").append(b).append(" : ").append(f(c)).append("\n\n");
                if (chosen == null && c <= 0.70) chosen = N;
            }
            rep.append("**Taille retenue N* = ").append(chosen == null ? "AUCUNE (calibration échouée ; plus grande taille de la grille utilisée)" : String.valueOf(chosen)).append("**\n");
        } else if (mode.equals("test")) {
            if (noise < 0) throw new IllegalArgumentException("--noise requis");
            List<Integer> sizes = new ArrayList<>(List.of(noise));
            if (sweep) for (int g : GRID) if (g != noise) sizes.add(g);
            Set<String> valSigs = new HashSet<>();
            EpisodeGenerator gen = new EpisodeGenerator();
            for (int i = 0; i < n; i++) valSigs.add(gen.generate(new EpisodeGenerator.Config(Lexicon.Split.VAL, EpisodeGenerator.Surfaces.A, 0), VAL_SEED + i).signature());
            for (int N : sizes) {
                Result id = evaluate(new EpisodeGenerator.Config(Lexicon.Split.TEST, EpisodeGenerator.Surfaces.A, N), TEST_SEED, n, vec);
                Result pa = evaluate(new EpisodeGenerator.Config(Lexicon.Split.TEST, EpisodeGenerator.Surfaces.B, N), TEST_SEED, n, vec);
                int overlap = 0;
                for (String s : id.signatures) if (valSigs.contains(s)) overlap++;
                rep.append("## TEST bruit=").append(N).append(N == noise ? " (taille retenue)" : " (balayage)").append(", n=").append(n).append("\n\n");
                rep.append("signatures TEST∩VAL = ").append(overlap).append("\n\n");
                rep.append(table("TEST-ID (surfaces A) bruit=" + N, id)).append(table("TEST-PARA (surfaces B, paraphrases) bruit=" + N, pa));
                rep.append(pairedTable("Écarts appariés TEST-ID bruit=" + N, id)).append(pairedTable("Écarts appariés TEST-PARA bruit=" + N, pa));
                if (N == noise) {
                    Result again = evaluate(new EpisodeGenerator.Config(Lexicon.Split.TEST, EpisodeGenerator.Surfaces.A, N), TEST_SEED, n, vec);
                    rep.append("Déterminisme : empreinte run1=").append(id.digest()).append(" run2=").append(again.digest()).append(id.digest().equals(again.digest()) ? " (identiques)" : " (DIFFÈRENT)").append("\n\n");
                }
            }
        } else throw new IllegalArgumentException(mode);
        System.out.println(rep);
        if (out != null) Files.writeString(Path.of(out), rep.toString());
    }
}
