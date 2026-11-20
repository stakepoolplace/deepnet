package RN.transformer;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertTrue;

import java.io.File;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.Assume;
import org.junit.Test;
import org.nd4j.linalg.api.buffer.DataType;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.factory.Nd4j;

import RN.utils.NDArrayUtils;

/**
 * Invariances du FORWARD que le gradient check ne peut pas détecter (il vérifie que le backward est cohérent avec
 * le forward, pas que le forward est juste) : causalité du décodeur, indépendance vis-à-vis du padding,
 * indépendance entre éléments d'un batch, cohérence entre l'inférence (generate) et le chemin d'entraînement.
 */
public class TransformerForwardInvarianceTest {

    private static final List<String> VOCAB = Arrays.asList("<PAD>", "<UNK>", "<START>", "<END>",
            "le", "la", "chat", "chien", "mange", "dort", "pomme", "sur", "table");
    private static final int LEN = 8;

    private static TransformerModel model(boolean trainABit) {
        Nd4j.getRandom().setSeed(3);
        Tokenizer tok = new Tokenizer(VOCAB, 16, LEN);
        TransformerModel m = new TransformerModel(2, 16, 2, 32, 0.0, tok.getVocabSize(), tok, 0.01f, 2);
        if (trainABit) { // éloigne les poids de l'initialisation (gamma != 1, etc.)
            DataGenerator g = new DataGenerator(Arrays.asList("le chat", "la chien", "le chat"),
                    Arrays.asList("mange la pomme", "dort sur la table", "dort"), tok, 3, LEN);
            m.setLossNormalization(TransformerModel.LossNormalization.MEAN_PER_TOKEN);
            for (int i = 0; i < 25; i++) m.train(g, 1);
        }
        return m;
    }

    private static INDArray ids(int[][] rows) {
        INDArray a = Nd4j.create(DataType.INT, rows.length, rows[0].length);
        for (int i = 0; i < rows.length; i++) for (int j = 0; j < rows[0].length; j++) a.putScalar(new int[] { i, j }, rows[i][j]);
        return a;
    }

    private static int[] enc(Tokenizer tok, String text, boolean pad) {
        List<Integer> l = tok.tokensToIds(tok.tokenize(text));
        int n = l.size();
        if (!pad) while (n > 0 && l.get(n - 1) == tok.getPadTokenId()) n--;
        int[] out = new int[n];
        for (int i = 0; i < n; i++) out[i] = l.get(i);
        return out;
    }

    /** Même chemin que TransformerModel.evaluateLoss : logits [batch, decLen, vocab]. */
    private static INDArray logits(TransformerModel m, int[][] encIds, int[][] decIds) {
        Tokenizer tok = m.tokenizer;
        INDArray e = ids(encIds), d = ids(decIds);
        INDArray encoded = m.getEncoder().encode(false, new Batch(e, null, tok));
        return m.getDecoder().decode(false, encoded, encoded, new Batch(d, null, tok),
                NDArrayUtils.createLookAheadMask(decIds.length, decIds[0].length),
                NDArrayUtils.createQueryPaddingMask(tok, e), NDArrayUtils.createKeyPaddingMask(tok, e),
                NDArrayUtils.createQueryPaddingMask(tok, d), NDArrayUtils.createKeyPaddingMask(tok, d));
    }

    private static double maxDiff(INDArray a, INDArray b) {
        return a.sub(b).amaxNumber().doubleValue();
    }

    private void forEachModel(java.util.function.Consumer<TransformerModel> check) {
        check.accept(model(false));
        check.accept(model(true));
    }

    @Test
    public void testDecoderIsCausal() {
        forEachModel(m -> {
            Tokenizer t = m.tokenizer;
            int[] e = enc(t, "le chat", true);
            int[] x = { 2, 4, 6, 8, 3, 0, 0, 0 };           // START le chat mange END PAD..
            int[] y = { 2, 4, 6, 9, 10, 11, 12, 5 };         // mêmes 3 premiers jetons, FUTUR différent
            INDArray a = logits(m, new int[][] { e }, new int[][] { x });
            INDArray b = logits(m, new int[][] { e }, new int[][] { y });
            for (int pos = 0; pos <= 2; pos++) { // positions dont le passé est identique
                double d = maxDiff(a.get(org.nd4j.linalg.indexing.NDArrayIndex.point(0), org.nd4j.linalg.indexing.NDArrayIndex.point(pos), org.nd4j.linalg.indexing.NDArrayIndex.all()),
                        b.get(org.nd4j.linalg.indexing.NDArrayIndex.point(0), org.nd4j.linalg.indexing.NDArrayIndex.point(pos), org.nd4j.linalg.indexing.NDArrayIndex.all()));
                assertTrue("le logit de la position " + pos + " dépend du futur (écart " + d + ") : fuite causale", d < 1e-5);
            }
            // contrôle de sensibilité : une position qui voit un jeton différent DOIT changer
            double dd = maxDiff(a.get(org.nd4j.linalg.indexing.NDArrayIndex.point(0), org.nd4j.linalg.indexing.NDArrayIndex.point(4), org.nd4j.linalg.indexing.NDArrayIndex.all()),
                    b.get(org.nd4j.linalg.indexing.NDArrayIndex.point(0), org.nd4j.linalg.indexing.NDArrayIndex.point(4), org.nd4j.linalg.indexing.NDArrayIndex.all()));
            assertTrue("le test n'est pas sensible (écart " + dd + ")", dd > 1e-4);
        });
    }

    @Test
    public void testEncoderPaddingDoesNotChangeDecoderLogits() {
        forEachModel(m -> {
            Tokenizer t = m.tokenizer;
            int[] dec = { 2, 8, 10, 3, 0, 0 };
            INDArray padded = logits(m, new int[][] { enc(t, "le chat", true) }, new int[][] { dec });
            INDArray bare = logits(m, new int[][] { enc(t, "le chat", false) }, new int[][] { dec });
            double d = maxDiff(padded, bare);
            assertTrue("le padding de l'ENTRÉE de l'encodeur change les logits du décodeur (écart " + d + ")", d < 1e-4);
        });
    }

    @Test
    public void testDecoderPaddingDoesNotChangeEarlierLogits() {
        forEachModel(m -> {
            Tokenizer t = m.tokenizer;
            int[] e = enc(t, "la chien", true);
            INDArray a = logits(m, new int[][] { e }, new int[][] { { 2, 8, 10, 3 } });
            INDArray b = logits(m, new int[][] { e }, new int[][] { { 2, 8, 10, 3, 0, 0, 0, 0 } });
            double d = maxDiff(a, b.get(org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.interval(0, 4), org.nd4j.linalg.indexing.NDArrayIndex.all()));
            assertTrue("le padding du décodeur change les logits des positions réelles (écart " + d + ")", d < 1e-4);
        });
    }

    @Test
    public void testBatchElementsAreIndependent() {
        forEachModel(m -> {
            Tokenizer t = m.tokenizer;
            int[] e1 = enc(t, "le chat", true), e2 = enc(t, "la chien sur la table", true);
            int[] d1 = { 2, 8, 10, 3, 0, 0, 0 }, d2 = { 2, 9, 11, 5, 12, 3, 0 };
            INDArray both = logits(m, new int[][] { e1, e2 }, new int[][] { d1, d2 });
            INDArray one = logits(m, new int[][] { e1 }, new int[][] { d1 });
            INDArray two = logits(m, new int[][] { e2 }, new int[][] { d2 });
            double a = maxDiff(both.get(org.nd4j.linalg.indexing.NDArrayIndex.interval(0, 1), org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all()), one);
            double b = maxDiff(both.get(org.nd4j.linalg.indexing.NDArrayIndex.interval(1, 2), org.nd4j.linalg.indexing.NDArrayIndex.all(), org.nd4j.linalg.indexing.NDArrayIndex.all()), two);
            assertTrue("mélange entre éléments du batch (écarts " + a + ", " + b + ")", a < 1e-4 && b < 1e-4);
        });
    }

    /**
     * Cohérence inférence/entraînement sur le modèle D2 v2 entraîné : le jeton choisi par generate() à chaque pas doit
     * être l'argmax des logits TEACHER-FORCED (chemin d'entraînement, entrée d'encodeur paddée) sur le même préfixe.
     */
    @Test
    public void testGenerateMatchesTeacherForcedPathOnTrainedModel() throws Exception {
        File ckpt = new File("target/nextword-experiment2/v2-D2-numeric-dynamic/best.ser");
        Assume.assumeTrue("checkpoint D2 v2 absent", ckpt.exists());
        Nd4j.getRandom().setSeed(42);
        Tokenizer tok = new Tokenizer(CorpusV2.vocabulary(), 64, CorpusV2.MAX_LEN);
        TransformerModel m = new TransformerModel(2, 64, 4, 256, 0.0, tok.getVocabSize(), tok, 0.001f, 50);
        m.loadState(ckpt.getAbsolutePath());
        int steps = 0, mismatches = 0;
        for (NextWordProtocol.Item it : CorpusV2.validationItems().subList(0, 60)) {
            String cont = NextWordProtocol.norm(m.generate(it.prefix, 8, 0.05, 1, 7L));
            List<String> toks = new ArrayList<>(Arrays.asList(cont.isEmpty() ? new String[0] : cont.split(" ")));
            toks.add("<END>");
            int[] e = enc(tok, it.prefix, true);
            List<Integer> dec = new ArrayList<>(Arrays.asList(tok.getStartTokenId()));
            for (String next : toks) {
                int[][] d = { dec.stream().mapToInt(Integer::intValue).toArray() };
                INDArray lg = logits(m, new int[][] { e }, d);
                int pos = dec.size() - 1;
                int arg = lg.get(org.nd4j.linalg.indexing.NDArrayIndex.point(0), org.nd4j.linalg.indexing.NDArrayIndex.point(pos),
                        org.nd4j.linalg.indexing.NDArrayIndex.all()).argMax(0).getInt(0);
                int want = tok.tokensToIds(Arrays.asList(next)).get(0);
                steps++;
                if (arg != want) mismatches++;
                dec.add(want);
            }
        }
        System.out.println("INVARIANCE generate vs teacher-forced : " + mismatches + " désaccords sur " + steps + " pas");
        assertEquals("generate() ne suit pas le chemin d'entraînement", 0, mismatches);
    }
}
