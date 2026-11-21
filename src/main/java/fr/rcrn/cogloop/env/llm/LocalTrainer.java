package fr.rcrn.cogloop.env.llm;

import RN.transformer.*;
import fr.rcrn.cogloop.env.*;
import fr.rcrn.cogloop.env.agent.SearchAgent;
import java.io.*;
import java.nio.file.*;
import java.util.*;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

/**
 * Entrainement DEPUIS ZERO du Transformer local par imitation (jeu d'ENTRAINEMENT uniquement). Demonstrations : trajectoires d'un enseignant de
 * recherche en ligne (SearchAgent a gros budget, sans connaissance du futur) ; chaque decision donne (prompt, action suivante) ; pour le bras (e)
 * s'ajoute un echantillon (enonce -> plan textuel nominal) par instance. Les alias de fentes sont retires au hasard a CHAQUE epoque.
 */
public final class LocalTrainer {
    private LocalTrainer() {}

    public record Sample(Prompt prompt, Action action, String planTarget) {}

    /** Agent d'enregistrement : delegue au SearchAgent enseignant, enregistre les prompts construits comme le ferait le bras. */
    static final class Recorder implements Agent {
        final SearchAgent teacher = new SearchAgent(20000);
        final PromptBuilder builder;
        final List<Sample> out = new ArrayList<>();
        final boolean memoryArm;
        Statement st;
        Recorder(boolean memoryArm, int window) { this.memoryArm = memoryArm; builder = new PromptBuilder(memoryArm, window); }
        @Override public String name() { return "RECORDER"; }
        @Override public void begin(Statement s, long seed) { st = s; teacher.begin(s, seed); builder.begin(s); }
        @Override public Action act(Observation obs) {
            if (memoryArm && out.isEmpty() && builder.planText.isEmpty()) {
                ExactSolver.Result r = ExactSolver.solveOnline(ExecState.fromView(st, obs.state()), 200_000);
                StringBuilder sb = new StringBuilder();
                if (r.found) for (ExactSolver.Timed t : r.plan) if (t.action().type() == ActionType.START) sb.append(t.action().task()).append(' ').append(t.action().mode()).append(' ');
                builder.planText = sb.toString().trim();
                out.add(new Sample(PromptSerializer.plan(st), null, builder.planText));
            }
            Prompt p = builder.next(obs);
            Action a = teacher.act(obs);
            out.add(new Sample(p, a, null));
            return a;
        }
    }

    public static List<Sample> demos(List<Instance> instances, boolean memoryArm, int window) {
        List<Sample> all = new ArrayList<>();
        for (Instance in : instances) {
            Recorder r = new Recorder(memoryArm, window);
            Episode.run(in.scenario, in.id, r, 1, Renderer.Paraphrases.TRAIN, 7001L);
            all.addAll(r.out);
        }
        return all;
    }

    public record Encoded(String input, String target) {}
    public static Encoded encode(Sample s, long aliasSeed) {
        LocalFormat f = new LocalFormat(s.prompt().statement(), aliasSeed);
        String in = f.encode(s.prompt());
        String tg = s.planTarget() != null ? f.encodePlan(s.planTarget()) : f.encodeAction(s.action());
        return new Encoded(in, tg);
    }

    public static List<String> buildVocabulary(List<Sample> train) {
        LinkedHashSet<String> v = new LinkedHashSet<>(LocalFormat.structuralVocabulary());
        for (int i = 0; i < train.size(); i++) {
            Encoded e = encode(train.get(i), 17L * i + 1);
            v.addAll(Arrays.asList(e.input().split("\\s+")));
            v.addAll(Arrays.asList(e.target().split("\\s+")));
        }
        return new ArrayList<>(v);
    }

    /** Generateur a longueurs variables (batches tries par longueur) : etend DataGenerator sans le modifier. */
    static final class VarLenGenerator extends DataGenerator {
        private final Tokenizer tok; private final int bs;
        private List<int[][]> batches = new ArrayList<>(); private int next;
        VarLenGenerator(Tokenizer tok, int bs) { super(List.of(""), List.of(""), tok, 1, 1); this.tok = tok; this.bs = bs; }
        void set(List<Encoded> enc, Random rng) {
            List<int[][]> pairs = new ArrayList<>();
            for (Encoded e : enc) pairs.add(new int[][]{ids(e.input()), ids(e.target())});
            pairs.sort(Comparator.comparingInt(p -> p[0].length));
            batches = new ArrayList<>();
            for (int i = 0; i < pairs.size(); i += bs) batches.add(pairs.subList(i, Math.min(pairs.size(), i + bs)).stream().flatMap(p -> Arrays.stream(p)).toArray(int[][]::new));
            // le dernier lot execute le trace d'attention de fin d'epoque (couteux) : on le choisit parmi les plus COURTS
            Collections.shuffle(batches.subList(1, batches.size()), rng);
            Collections.swap(batches, 0, batches.size() - 1);
            next = 0;
        }
        private int[] ids(String text) {
            String[] w = text.split("\\s+"); int[] a = new int[w.length + 2];
            a[0] = tok.getStartTokenId();
            for (int i = 0; i < w.length; i++) a[i + 1] = tok.getTokenToId().getOrDefault(w[i], tok.getUnkTokenId());
            a[w.length + 1] = tok.getEndTokenId();
            return a;
        }
        @Override public boolean hasNextBatch() { return next < batches.size(); }
        @Override public void reset() { next = 0; }
        @Override public Batch getNextBatch() {
            int[][] b = batches.get(next++);
            int n = b.length / 2, li = 0, lt = 0;
            for (int i = 0; i < n; i++) { li = Math.max(li, b[2 * i].length); lt = Math.max(lt, b[2 * i + 1].length); }
            INDArray in = Nd4j.zeros(DataType.INT, n, li), tg = Nd4j.zeros(DataType.INT, n, lt);
            for (int i = 0; i < n; i++) {
                for (int j = 0; j < b[2 * i].length; j++) in.putScalar(new int[]{i, j}, b[2 * i][j]);
                for (int j = 0; j < b[2 * i + 1].length; j++) tg.putScalar(new int[]{i, j}, b[2 * i + 1][j]);
            }
            return new Batch(in, tg, tok);
        }
    }

    public record TrainReport(List<Double> epochLoss, List<Double> epochSeconds, List<Double> valAccuracy, int params, int samples, int epochs, double totalSeconds, int vocab) {}

    /** Parametres du budget d'entrainement (voir l'amendement de pre-enregistrement). */
    public static TrainReport train(LocalTransformerClient clientHolder[], List<Sample> train, List<Sample> valSamples, int epochs, double maxMinutes, int batchSize,
                                    float lr, Path outDir, long seed) throws Exception {
        List<String> vocab = buildVocabulary(train);
        TransformerModel m = LocalTransformerClient.newModel(vocab, lr, 100, seed);
        VarLenGenerator gen = new VarLenGenerator(m.tokenizer, batchSize);
        PrintStream real = System.out, mute = new PrintStream(OutputStream.nullOutputStream());
        List<Double> losses = new ArrayList<>(), secs = new ArrayList<>(), acc = new ArrayList<>();
        long t0 = System.nanoTime();
        Random rng = new Random(seed);
        int params = m.getCombinedParameters().stream().mapToInt(a -> (int) a.length()).sum();
        for (int e = 1; e <= epochs; e++) {
            long te = System.nanoTime();
            List<Encoded> enc = new ArrayList<>();
            for (int i = 0; i < train.size(); i++) enc.add(encode(train.get(i), rng.nextLong()));
            gen.set(enc, rng);
            System.setOut(mute);
            float loss;
            try { loss = m.train(gen, 1); } finally { System.setOut(real); }
            double s = (System.nanoTime() - te) / 1e9;
            losses.add((double) loss); secs.add(s);
            real.printf(Locale.ROOT, "epoch %d/%d loss=%.4f (%.0fs)%n", e, epochs, loss, s);
            LocalTransformerClient.save(m, vocab, outDir);
            Files.writeString(outDir.resolve("loss.csv"), "epoch;loss;seconds\n" + csv(losses, secs));
            double total = (System.nanoTime() - t0) / 60e9;
            if (total > maxMinutes) { real.println("budget temps atteint (" + String.format(Locale.ROOT, "%.1f", total) + " min)"); break; }
        }
        clientHolder[0] = new LocalTransformerClient("TRANSFORMER_LOCAL", m);
        return new TrainReport(losses, secs, acc, params, train.size(), losses.size(), (System.nanoTime() - t0) / 1e9, vocab.size());
    }
    private static String csv(List<Double> l, List<Double> s) {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < l.size(); i++) sb.append(i + 1).append(';').append(String.format(Locale.ROOT, "%.5f;%.1f", l.get(i), s.get(i))).append('\n');
        return sb.toString();
    }

    /** Precision d'action pas a pas (decodage contraint, alias fixes par echantillon) : action exacte, verbe exact, tache exacte (si START/ABORT). */
    public static double[] stepAccuracy(LocalTransformerClient c, List<Sample> samples, int max) {
        int n = 0, exact = 0, verb = 0, target = 0, nTarget = 0;
        for (Sample s : samples) {
            if (s.action() == null) continue;
            if (n >= max) break;
            n++;
            Action a = ActionParser.parse(c.complete(s.prompt()));
            if (a == null) continue;
            if (a.equals(s.action())) exact++;
            if (a.type() == s.action().type()) verb++;
            if (s.action().type() != ActionType.WAIT) { nTarget++; if (Objects.equals(a.task(), s.action().task())) target++; }
        }
        return new double[]{n == 0 ? 0 : (double) exact / n, n == 0 ? 0 : (double) verb / n, nTarget == 0 ? 0 : (double) target / nTarget, n};
    }
}
