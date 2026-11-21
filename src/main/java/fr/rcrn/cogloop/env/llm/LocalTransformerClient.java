package fr.rcrn.cogloop.env.llm;

import RN.transformer.*;
import RN.utils.NDArrayUtils;
import java.io.IOException;
import java.nio.file.*;
import java.util.*;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;
import org.nd4j.linalg.indexing.NDArrayIndex;

/**
 * "Transformer local (petit)" : encodeur-decodeur RN.transformer entraine DEPUIS ZERO (pas un LLM pre-entraine), exposé comme LlmClient.
 * Decodage glouton CONTRAINT PAR LA GRAMMAIRE (action bien formee : verbe, alias de tache de l'enonce, mode existant pour cette tache ;
 * plan : suite de paires (tache, mode) sans doublon). Le decodage n'appelle JAMAIS l'executeur et ne lit pas l'etat : il ne filtre pas la legalite.
 */
public final class LocalTransformerClient implements LlmClient {
    public static final int D_MODEL = 64, LAYERS = 2, HEADS = 4, DFF = 256, MAX_LEN = 1600;
    private final TransformerModel model;
    private final Tokenizer tok;
    private final String label;
    private LocalFormat format;

    private fr.rcrn.cogloop.env.Statement cached;

    public LocalTransformerClient(String label, TransformerModel model) { this.label = label; this.model = model; this.tok = model.tokenizer; }
    @Override public String name() { return label; }
    public TransformerModel model() { return model; }

    /** Construit un modele neuf sur un vocabulaire ferme. */
    public static TransformerModel newModel(List<String> vocabulary, float lr, int warmup, long seed) {
        Nd4j.getRandom().setSeed(seed);
        Tokenizer t = new Tokenizer(vocabulary, D_MODEL, MAX_LEN);
        TransformerModel m = new TransformerModel(LAYERS, D_MODEL, HEADS, DFF, 0.0, t.getVocabSize(), t, lr, warmup);
        m.getOptimizer().setMaxEpochs(Integer.MAX_VALUE);
        return m;
    }
    public static void save(TransformerModel m, List<String> vocabulary, Path dir) throws IOException {
        Files.createDirectories(dir);
        Files.write(dir.resolve("vocab.txt"), vocabulary);
        m.saveState(dir.resolve("model.ser").toString());
    }
    public static TransformerModel load(Path dir) throws Exception {
        List<String> vocab = Files.readAllLines(dir.resolve("vocab.txt"));
        TransformerModel m = newModel(vocab, 0.001f, 50, 1L);
        m.loadState(dir.resolve("model.ser").toString());
        m.setTrained(true);
        return m;
    }

    @Override public synchronized String complete(Prompt p) {
        if (cached != p.statement()) { cached = p.statement(); format = new LocalFormat(p.statement(), 31L * p.statement().tasks().get(0).id().hashCode() + p.statement().deadline()); }
        String input = format.encode(p);
        boolean plan = p.kind().equals("PLAN");
        List<String> out = decode(input, plan);
        if (plan) return pairsText(out);
        return format.decodeToText(out, false);
    }
    private String pairsText(List<String> out) { return format.decodeToText(out, true); }

    private Set<Integer> ids(Collection<String> toks) { Set<Integer> s = new HashSet<>(); for (String t : toks) { Integer i = tok.getTokenToId().get(t); if (i != null) s.add(i); } return s; }

    /** Grammaire : retourne les jetons autorises (ensemble d'ids) et si END est autorise, selon la sortie partielle. */
    private record Allowed(Set<Integer> ids, boolean end) {}
    private Allowed grammar(List<String> out, boolean plan) {
        Set<String> tasks = format.taskAliases();
        if (!plan) {
            if (out.isEmpty()) return new Allowed(ids(List.of("START", "ABORT", "WAIT")), false);
            String v = out.get(0);
            if (v.equals("WAIT")) return new Allowed(Set.of(), true);
            if (out.size() == 1) return new Allowed(ids(tasks), false);
            if (v.equals("ABORT")) return new Allowed(Set.of(), true);
            if (out.size() == 2) { int n = format.modesOf(out.get(1)); List<String> d = new ArrayList<>(); for (int i = 0; i < n; i++) d.add("" + i); return new Allowed(ids(d), false); }
            return new Allowed(Set.of(), true);
        }
        if (out.size() % 2 == 0) {
            Set<String> left = new LinkedHashSet<>(tasks);
            for (int i = 0; i < out.size(); i += 2) left.remove(out.get(i));
            return new Allowed(ids(left), true);
        }
        int n = format.modesOf(out.get(out.size() - 1)); List<String> d = new ArrayList<>(); for (int i = 0; i < n; i++) d.add("" + i);
        return new Allowed(ids(d), false);
    }

    private List<String> decode(String input, boolean plan) {
        List<Integer> in = new ArrayList<>();
        in.add(tok.getStartTokenId());
        for (String w : input.split("\\s+")) in.add(tok.getTokenToId().getOrDefault(w, tok.getUnkTokenId()));
        in.add(tok.getEndTokenId());
        INDArray data = Nd4j.create(DataType.INT, 1, in.size());
        for (int j = 0; j < in.size(); j++) data.putScalar(new int[]{0, j}, in.get(j));
        Batch eb = new Batch(data, null, tok);
        INDArray enc = model.encoder.encode(false, eb);
        INDArray qs = NDArrayUtils.createQueryPaddingMask(tok, eb.getData()), ks = NDArrayUtils.createKeyPaddingMask(tok, eb.getData());
        List<Integer> ids = new ArrayList<>(); ids.add(tok.getStartTokenId());
        List<String> out = new ArrayList<>();
        int max = plan ? 2 * format.taskAliases().size() + 1 : 3;
        for (int step = 0; step <= max; step++) {
            Allowed al = grammar(out, plan);
            if (al.ids().isEmpty() && al.end()) break;
            INDArray dec = Nd4j.create(DataType.INT, 1, ids.size());
            for (int j = 0; j < ids.size(); j++) dec.putScalar(new int[]{0, j}, ids.get(j));
            Batch db = new Batch(dec, null, tok);
            INDArray logits = model.decoder.decode(false, enc, tok.lookupEmbeddings(dec), db,
                    NDArrayUtils.createLookAheadMask(1, ids.size()), qs, ks,
                    NDArrayUtils.createQueryPaddingMask(tok, dec), NDArrayUtils.createKeyPaddingMask(tok, dec));
            INDArray last = logits.get(NDArrayIndex.point(0), NDArrayIndex.point(ids.size() - 1), NDArrayIndex.all()).dup();
            int best = -1; double bv = Double.NEGATIVE_INFINITY;
            for (int id : al.ids()) { double v = last.getDouble(id); if (v > bv) { bv = v; best = id; } }
            if (al.end()) { double ve = last.getDouble(tok.getEndTokenId()); if (best < 0 || ve > bv) { break; } }
            if (best < 0) break;
            ids.add(best);
            out.add(tok.getIdToTokenMap().get(best));
        }
        return out;
    }
}
