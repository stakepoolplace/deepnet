package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.focus.*;
import fr.rcrn.neural.ad.*;

import java.util.*;

import org.junit.jupiter.api.Test;

/**
 * Moteur de zoom générique (ZOOM-01 à ZOOM-18). Aucun test ne connaît un domaine : les « concepts » sont des nœuds à embeddings aléatoires.
 */
public class FocusEngineTest {
    static final int D = 8;
    static final int IS_A = 0, RELATED = 1, SIM = 2;

    static RelationSchema schema() {
        RelationSchema s = new RelationSchema();
        s.register("IS_A", true);
        s.register("RELATED", false);
        s.register("SIMILAR", false);
        return s;
    }

    static Mat randomEmb(Random r) {
        Mat m = new Mat(1, D);
        for (int i = 0; i < D; i++) m.v[i] = r.nextGaussian();
        return m;
    }

    /** Arbre : 0 racine ; 1,2 enfants ; 3,4 sous 1 ; 5,6 sous 2. */
    static FocusGraph tree(long seed, String prefix) {
        Random r = new Random(seed);
        FocusGraph g = new FocusGraph(schema(), D);
        for (int i = 0; i < 7; i++) g.addNode(randomEmb(r), prefix + i);
        g.addEdge(1, 0, IS_A, 1); g.addEdge(2, 0, IS_A, 1);
        g.addEdge(3, 1, IS_A, 1); g.addEdge(4, 1, IS_A, 1);
        g.addEdge(5, 2, IS_A, 1); g.addEdge(6, 2, IS_A, 1);
        return g;
    }

    static ZoomEngine engine(ParamStore ps, int hops) { return new ZoomEngine(ps, "z", D, 16, 3, hops, new Random(3)); }

    static double mass(Mat f, int... nodes) { double s = 0; for (int n : nodes) s += f.v[n]; return s; }

    @Test
    public void zoom01_zoomInTowardSpecificConcepts() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(1, "n");
        Mat f = engine(ps, 3).zoomIn(g, g.oneHot(1));
        assertEquals(0.5, f.v[3], 1e-9);
        assertEquals(0.5, f.v[4], 1e-9);
        assertEquals(1.0, mass(f, 3, 4), 1e-9);
        Mat f2 = engine(ps, 3).zoomIn(g, f);
        assertEquals(0.0, mass(f2, 0, 1, 2, 5, 6), 1e-9, "les feuilles n'ont pas d'enfants : la masse s'annule (sous-stochastique), jamais ne fuit vers d'autres branches");
    }

    @Test
    public void zoom02_zoomOutTowardAbstractions() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(2, "n");
        ZoomEngine e = engine(ps, 3);
        Mat f = e.zoomOut(g, g.oneHot(3));
        assertEquals(1.0, f.v[1], 1e-9);
        Mat f2 = e.zoomOut(g, f);
        assertEquals(1.0, f2.v[0], 1e-9, "deux dézooms : on atteint l'abstraction la plus générale");
    }

    @Test
    public void zoom03_lateralMovesBetweenBranches() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(3, "n");
        ZoomEngine e = engine(ps, 3);
        // (a) entre frères : monter puis descendre (aucune règle « frère » dans le moteur)
        Mat sib = e.zoomIn(g, e.zoomOut(g, g.oneHot(3)));
        assertEquals(0.5, sib.v[3], 1e-9);
        assertEquals(0.5, sib.v[4], 1e-9);
        // (b) entre branches : 2 dézooms puis 2 zooms
        Mat branch = e.zoomIn(g, e.zoomIn(g, e.zoomOut(g, e.zoomOut(g, g.oneHot(3)))));
        assertEquals(1.0, mass(branch, 3, 4, 5, 6), 1e-9);
        assertEquals(0.5, mass(branch, 5, 6), 1e-9, "la moitié de la masse a changé de branche");
        // (c) relation transversale explicite : déplacement latéral direct
        g.addEdge(4, 5, RELATED, 1.0);
        Mat lat = e.lateral(g, g.oneHot(4));
        assertEquals(1.0, lat.v[5], 1e-9);
    }

    @Test
    public void zoom04_multipleSimultaneousFocals() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(4, "n");
        ZoomEngine e = engine(ps, 3);
        ZoomEngine.Setting s = ZoomEngine.fixed(0.3, 0.1, 0.5, 0.1, 1.0);
        List<Mat> rhos = List.of(e.proximity(g, g.oneHot(1), s), e.proximity(g, g.oneHot(2), s));
        Mat rho = e.mix(rhos, new double[] { 0.5, 0.5 });
        assertEquals(rho.v[1], rho.v[2], 1e-9);
        assertTrue(rho.v[3] > rho.v[0] && rho.v[5] > rho.v[0], "les deux voisinages sont éclairés simultanément");
        assertEquals(rho.v[3], rho.v[6], 1e-9);
    }

    @Test
    public void zoom05_focalModifiesAttentionWeights() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(5, "n");
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(7));
        Mat Q = new Mat(1, D);                                         // requête nulle : seul l'a priori de focale départage
        ZoomEngine.Setting s = ZoomEngine.fixed(0.2, 0.0, 0.8, 0.0, 0.5);
        Mat a1 = att.forward(Q, g.embeddings(), e.proximity(g, g.oneHot(1), s), null).weights;
        Mat a2 = att.forward(Q, g.embeddings(), e.proximity(g, g.oneHot(2), s), null).weights;
        Mat plain = att.forward(Q, g.embeddings(), null, null).weights;
        assertTrue(a1.v[3] > a1.v[5] * 5 && a2.v[5] > a2.v[3] * 5, "la focale déplace le poids vers sa sous-branche");
        assertEquals(plain.v[3], plain.v[5], 1e-9, "sans focale : attention uniforme à requête nulle");
    }

    @Test
    public void zoom06_residualInfluenceOutsideFocus() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(6, "n");
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(8));
        Mat a = att.forward(new Mat(1, D), g.embeddings(), e.proximity(g, g.oneHot(3), ZoomEngine.fixed(1, 0, 0, 0, 3.0)), null).weights;
        double mn = 9, mx = 0;
        for (double x : a.v) { mn = Math.min(mn, x); mx = Math.max(mx, x); }
        double bound = Math.pow(1e-3 / (1 + 1e-3), att.beta());
        assertTrue(mn > 0, "aucun nœud n'est exclu");
        assertTrue(mn / mx >= bound - 1e-12, "rapport minimal borné : " + mn / mx + " >= " + bound);
        assertTrue(a.v[6] > 0 && a.v[6] < a.v[3], "un nœud lointain garde une influence non nulle mais faible");
    }

    @Test
    public void zoom07_dynamicNewFocalCreation() {
        ParamStore ps = new ParamStore();
        FocusGraph g = tree(7, "n");
        ZoomEngine e = engine(ps, 3);
        FocalComposer fc = new FocalComposer(ps, "fc", D, 16, new Random(9));
        Mat w = new Mat(1, g.size());
        w.v[5] = 0.5; w.v[6] = 0.4; w.v[3] = 0.1;
        int before = g.size(), edgesBefore = g.edges().size();
        FocalComposer.Candidate c = fc.propose(g, w, 2);
        assertEquals(Set.of(5, 6), Set.of(c.constituents()[0], c.constituents()[1]));
        FocalComposer.Created created = fc.commit(g, c, IS_A, "focale");
        assertEquals(before + 1, g.size());
        assertEquals(edgesBefore + 2, g.edges().size());
        Mat in = e.zoomIn(g, g.oneHot(created.node()));
        assertEquals(1.0, mass(in, 5, 6), 1e-9, "la nouvelle focale donne accès à ses constituants");
        Mat out = e.zoomOut(g, g.oneHot(5));
        assertEquals(0.5, out.v[2], 1e-9);
        assertEquals(0.5, out.v[created.node()], 1e-9, "depuis un constituant on remonte aussi vers la focale créée");
    }

    @Test
    public void zoom08_memorisedFocalIsReusableWithoutRetraining() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusGraph g1 = tree(8, "a");
        FocalMemory mem = new FocalMemory(4, D);
        Mat stored = g1.nodeEmbedding(5).detach();
        mem.add(stored);
        List<double[]> before = ps.snapshot();
        FocusGraph g2 = tree(80, "b");                                          // autre épisode : autres concepts
        g2.addNode(stored.detach(), "proche");                                  // un concept dont l'embedding ressemble à la focale mémorisée
        List<Integer> mem2 = mem.attach(g2, SIM, 0.9);
        assertEquals(1, mem2.size());
        assertTrue(g2.edges().stream().anyMatch(ed -> ed.src() == mem2.get(0) && ed.dst() == 7 && ed.type() == SIM), "relation de similarité créée");
        Mat reached = e.lateral(g2, g2.oneHot(mem2.get(0)));
        assertEquals(1.0, reached.v[7], 1e-9, "la focale rappelée atteint le concept similaire");
        for (int i = 0; i < before.size(); i++) assertArrayEquals(before.get(i), ps.snapshot().get(i), 0.0, "aucun poids modifié");
        assertThrows(IllegalArgumentException.class, () -> mem.add(Mat.row(Double.NaN, 0, 0, 0, 0, 0, 0, 0)));
    }

    @Test
    public void zoom09_invarianceToConceptNames() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(10));
        FocusGraph g1 = tree(9, "chat"), g2 = tree(9, "x_" + 1234);              // mêmes embeddings et structure, noms différents
        Mat q = randomEmb(new Random(11));
        ZoomEngine.Setting s = ZoomEngine.fixed(0.2, 0.3, 0.4, 0.1, 0.7);
        Mat a1 = att.forward(q, g1.embeddings(), e.proximity(g1, g1.oneHot(1), s), null).weights;
        Mat a2 = att.forward(q, g2.embeddings(), e.proximity(g2, g2.oneHot(1), s), null).weights;
        assertArrayEquals(a1.v, a2.v, 0.0);
        // permutation des nœuds : poids permutés
        int[] perm = { 4, 2, 6, 0, 1, 5, 3 };                                    // nouvelle position -> ancien indice
        FocusGraph gp = new FocusGraph(schema(), D);
        int[] inv = new int[7];
        for (int i = 0; i < 7; i++) { gp.addNode(g1.nodeEmbedding(perm[i]), "p" + i); inv[perm[i]] = i; }
        for (FocusGraph.Edge ed : g1.edges()) gp.addEdge(inv[ed.src()], inv[ed.dst()], ed.type(), ed.w());
        Mat ap = att.forward(q, gp.embeddings(), e.proximity(gp, gp.oneHot(inv[1]), s), null).weights;
        for (int i = 0; i < 7; i++) assertEquals(a1.v[perm[i]], ap.v[i], 1e-12);
    }

    @Test
    public void zoom10_sensitiveToRelationStructure() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        Random r = new Random(12);
        FocusGraph g1 = new FocusGraph(schema(), D), g2 = new FocusGraph(schema(), D);
        List<Mat> embs = new ArrayList<>();
        for (int i = 0; i < 4; i++) embs.add(randomEmb(r));
        for (FocusGraph g : List.of(g1, g2)) for (int i = 0; i < 4; i++) g.addNode(embs.get(i), "n" + i);
        g1.addEdge(2, 0, IS_A, 1); g1.addEdge(3, 1, IS_A, 1);                    // 2 sous 0, 3 sous 1
        g2.addEdge(3, 0, IS_A, 1); g2.addEdge(2, 1, IS_A, 1);                    // câblage inversé
        ZoomEngine.Setting s = ZoomEngine.fixed(0.2, 0, 0.8, 0, 1.0);
        Mat r1 = e.proximity(g1, g1.oneHot(0), s), r2 = e.proximity(g2, g2.oneHot(0), s);
        assertTrue(r1.v[2] > 0.1 && r1.v[3] == 0.0);
        assertTrue(r2.v[3] > 0.1 && r2.v[2] == 0.0, "les mêmes embeddings avec des relations différentes donnent une attention différente");
    }

    /** Hiérarchie aléatoire à plusieurs parents, tailles et domaines différents. */
    static FocusGraph randomHierarchy(long seed, int n, int extraParents) {
        Random r = new Random(seed);
        FocusGraph g = new FocusGraph(schema(), D);
        for (int i = 0; i < n; i++) g.addNode(randomEmb(r), "x" + i);
        for (int i = 1; i < n; i++) {
            g.addEdge(i, r.nextInt(i), IS_A, 1);
            for (int k = 0; k < extraParents; k++) if (r.nextBoolean()) g.addEdge(i, r.nextInt(i), IS_A, 1);
        }
        return g;
    }

    @Test
    public void zoom11_sameEngineOnSeveralDomainsWithoutSpecificCode() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        int[] sizes = { 12, 25, 40 };
        for (int k = 0; k < sizes.length; k++) {                                  // « domaines » : tailles, structures et embeddings différents
            FocusGraph g = randomHierarchy(100 + k, sizes[k], 1);
            for (int node = 0; node < sizes[k]; node++) {
                Set<Integer> children = new HashSet<>(), parents = new HashSet<>();
                for (FocusGraph.Edge ed : g.edges()) { if (ed.dst() == node) children.add(ed.src()); if (ed.src() == node) parents.add(ed.dst()); }
                Mat in = e.zoomIn(g, g.oneHot(node)), out = e.zoomOut(g, g.oneHot(node));
                for (int j = 0; j < sizes[k]; j++) {
                    assertEquals(children.contains(j), in.v[j] > 1e-9, "zoom avant : domaine " + k + " nœud " + node);
                    assertEquals(parents.contains(j), out.v[j] > 1e-9, "zoom arrière : domaine " + k + " nœud " + node);
                }
            }
        }
    }

    @Test
    public void zoom12_cyclesAndNonTreeGraphsAreStable() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 8);
        Random r = new Random(13);
        FocusGraph g = new FocusGraph(schema(), D);
        for (int i = 0; i < 8; i++) g.addNode(randomEmb(r), "c" + i);
        g.addEdge(1, 0, IS_A, 1); g.addEdge(2, 1, IS_A, 1); g.addEdge(0, 2, IS_A, 1);       // cycle hiérarchique 0 <- 1 <- 2 <- 0
        g.addEdge(3, 1, IS_A, 1); g.addEdge(3, 2, IS_A, 1);                                    // deux parents
        g.addEdge(4, 3, RELATED, 1); g.addEdge(5, 5, RELATED, 1); g.addEdge(6, 7, IS_A, 1);     // transversale, boucle sur soi, composante isolée
        for (double[] st : new double[][] { { 1, 1, 1, 1 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 }, { 1, 0, 0, 0 } }) {
            for (double lam : new double[] { 0.05, 1.0, 3.0 }) {
                for (int f0 = 0; f0 < 8; f0++) {
                    Mat rho = e.proximity(g, g.oneHot(f0), ZoomEngine.fixed(st[0], st[1], st[2], st[3], lam));
                    double sum = 0;
                    for (double x : rho.v) { assertFalse(Double.isNaN(x) || Double.isInfinite(x)); assertTrue(x >= -1e-12); sum += x; }
                    assertTrue(sum <= 1 + 1e-9, "masse bornée : " + sum);
                }
            }
        }
        Mat f = g.oneHot(0);
        for (int i = 0; i < 50; i++) f = e.zoomOut(g, f);                                   // tourner dans le cycle ne diverge pas
        double s = 0;
        for (double x : f.v) { assertFalse(Double.isNaN(x)); s += x; }
        assertEquals(1.0, s, 1e-9);
    }

    @Test
    public void zoom13_zoomingNeverDestroysConceptsOrRelations() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusGraph g = tree(14, "n");
        g.addEdge(4, 5, RELATED, 1);
        String before = g.fingerprint();
        Mat f = g.oneHot(3);
        f = e.zoomOut(g, f); f = e.zoomOut(g, f); f = e.zoomIn(g, f); f = e.zoomIn(g, f); f = e.lateral(g, f);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(15));
        att.forward(randomEmb(new Random(16)), g.embeddings(), e.proximity(g, f, ZoomEngine.fixed(1, 1, 1, 1, 1.0)), null);
        assertEquals(before, g.fingerprint(), "nœuds, arêtes et embeddings strictement inchangés");
        Mat back = e.zoomIn(g, e.zoomOut(g, g.oneHot(3)));
        assertEquals(0.5, back.v[3], 1e-9);
        assertEquals(0.5, back.v[4], 1e-9);
        assertEquals(7, g.size());
    }

    static double entropy(Mat rho) {
        double s = 0;
        for (double x : rho.v) s += x;
        double h = 0;
        for (double x : rho.v) { double p = x / s; if (p > 1e-15) h -= p * Math.log(p); }
        return h;
    }

    @Test
    public void zoom14_zoomIsContinuousNotAFewDiscreteLevels() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 6);
        FocusGraph g = randomHierarchy(17, 30, 1);
        double prev = -1;
        for (double lam : new double[] { 3.0, 2.0, 1.2, 0.8, 0.5, 0.3, 0.1 }) {
            double h = entropy(e.proximity(g, g.oneHot(5), ZoomEngine.fixed(0.25, 0.25, 0.25, 0.25, lam)));
            assertTrue(h >= prev - 1e-12, "l'étendue de la focale croît quand la résolution diminue : " + h + " >= " + prev);
            prev = h;
        }
        double a = entropy(e.proximity(g, g.oneHot(5), ZoomEngine.fixed(0.25, 0.25, 0.25, 0.25, 1.00)));
        double b = entropy(e.proximity(g, g.oneHot(5), ZoomEngine.fixed(0.25, 0.25, 0.25, 0.25, 1.01)));
        assertTrue(a != b && Math.abs(a - b) < 0.05, "variation continue (pas de saut entre niveaux)");
    }

    @Test
    public void zoom15_gradientsAreExactThroughTheWholeEngine() {
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(18));
        FocusGraph g = tree(19, "n");
        Mat control = randomEmb(new Random(20)), q = randomEmb(new Random(21)), target = randomEmb(new Random(22));
        double err = GradCheck.maxRelError(() -> {
            Tape.reset();
            ZoomEngine.Setting s = e.setting(control);
            Mat rho = e.proximity(g, g.oneHot(1), s);
            Mat out = att.forward(q, g.embeddings(), rho, null).out;
            return Ops.mse(out, target);
        }, ps, 12, 4);
        assertTrue(err < 1e-5, "erreur relative des gradients : " + err);
    }

    @Test
    public void zoom16_attentionPriorGradientFlowsToEmbeddings() {
        // les embeddings de nœuds (paramètres du modèle appelant) reçoivent du gradient via l'attention focalisée
        ParamStore ps = new ParamStore();
        Param table = ps.add(Param.normal("t", 7, D, 0.5, new Random(23)));
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(24));
        Random r = new Random(25);
        Tape.reset();
        FocusGraph g = new FocusGraph(schema(), D);
        for (int i = 0; i < 7; i++) g.addNode(Ops.gatherRows(table, new int[] { i }), "n" + i);
        g.addEdge(1, 0, IS_A, 1); g.addEdge(2, 0, IS_A, 1); g.addEdge(3, 1, IS_A, 1);
        Mat out = att.forward(randomEmb(r), g.embeddings(), e.proximity(g, g.oneHot(0), ZoomEngine.fixed(0.2, 0.2, 0.5, 0.1, 1.0)), null).out;
        Tape.backward(Ops.meanAll(Ops.mul(out, out)));
        double s = 0;
        for (double x : table.g) s += Math.abs(x);
        assertTrue(s > 0);
    }

    @Test
    public void zoom17_newFocalImprovesAttentionOnItsConstituents() {
        // une focale créée sert de nouveau point de focalisation : l'a priori favorise ses constituants et leurs voisins
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusAttention att = new FocusAttention(ps, "att", D, 1e-3, new Random(26));
        FocusGraph g = tree(27, "n");
        int fnode = g.addAbstraction(randomEmb(new Random(28)), new int[] { 3, 6 }, IS_A, "focale");
        Mat q = new Mat(1, D);
        ZoomEngine.Setting s = ZoomEngine.fixed(0.2, 0, 0.8, 0, 1.0);
        Mat a = att.forward(q, g.embeddings(), e.proximity(g, g.oneHot(fnode), s), null).weights;
        assertTrue(a.v[3] > 3 * a.v[4] && a.v[6] > 3 * a.v[5], "les constituants de la focale (3 et 6) dominent leurs frères (4 et 5)");
    }

    @Test
    public void zoom18_everyFocalIsHandledByTheSameMechanismAcrossDomains() {
        // même moteur, mêmes paramètres, trois graphes de domaines différents : le même réglage produit la même navigation structurelle
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        ZoomEngine.Setting s = ZoomEngine.fixed(0.0, 1.0, 0.0, 0.0, 1.0);
        for (long seed : new long[] { 200, 201, 202 }) {
            FocusGraph g = randomHierarchy(seed, 20, 0);
            for (int leaf = 1; leaf < 20; leaf++) {
                int parent = -1;
                for (FocusGraph.Edge ed : g.edges()) if (ed.src() == leaf) parent = ed.dst();
                Mat rho = e.proximity(g, g.oneHot(leaf), s);
                assertEquals(Math.exp(-1.0) / (1 + Math.exp(-2.0)), rho.v[parent] / rho.v[leaf], 1e-9, "rapport exp(-lambda)·sigmoid(porte) entre 1 et 0 pas, identique dans tous les domaines");
            }
        }
    }

    @Test
    public void zoom19_logEpsAndNormRowsHaveExactGradients() {
        ParamStore ps = new ParamStore();
        Param a = ps.add(Param.normal("a", 3, 5, 0.5, new Random(30)));
        Mat w = randomEmb(new Random(31));
        Mat w5 = new Mat(5, 1);
        for (int i = 0; i < 5; i++) w5.v[i] = Math.sin(i + 1);
        double err = GradCheck.maxRelError(() -> {
            Tape.reset();
            Mat pos = Ops.mul(Ops.sigmoid(a), Ops.sigmoid(a));
            return Ops.meanAll(Ops.matmul(Ops.logEps(Ops.normRows(pos), 1e-3), w5));
        }, ps, 15, 5);
        assertTrue(err < 1e-5, "gradient logEps/normRows : " + err);
    }

    @Test
    public void zoom20_pathSettingExpressesExactHopTargetsAndNonStationaryRoutes() {
        // v2 : directions par saut + profil libre. « 2 sauts exactement vers le haut » et « monter puis descendre » (frères)
        ParamStore ps = new ParamStore();
        ZoomEngine e = engine(ps, 3);
        FocusGraph g = tree(40, "n");
        double[] up = { 0, 1, 0, 0 }, down = { 0, 0, 1, 0 };
        Mat rhoUp2 = e.proximity(g, g.oneHot(3), ZoomEngine.path(new double[][] { up, up, up }, new double[] { 0, 0, 1, 0 }));
        assertTrue(rhoUp2.v[0] > 0 && mass(rhoUp2, 1, 2, 3, 4, 5, 6) == 0.0, "profil piqué à 2 sauts : seul le grand-parent reçoit de la masse");
        Mat rhoSib = e.proximity(g, g.oneHot(3), ZoomEngine.path(new double[][] { up, down, up }, new double[] { 0, 0, 1, 0 }));
        assertEquals(rhoSib.v[3], rhoSib.v[4], 1e-12);
        assertTrue(rhoSib.v[4] > 0 && mass(rhoSib, 0, 1, 2, 5, 6) == 0.0, "monter puis descendre : les frères (et la focale), jamais le grand-parent");
        // le noyau v1 (décroissant) ne peut pas viser le grand-parent plutôt que le parent : cas limite documenté
        Mat v1 = e.proximity(g, g.oneHot(3), ZoomEngine.fixed(0, 1, 0, 0, 1.0));
        assertTrue(v1.v[1] > v1.v[0]);
        // gradient exact avec la politique apprise v2
        Mat control = randomEmb(new Random(41)), target = randomEmb(new Random(42));
        FocusAttention att = new FocusAttention(ps, "att2", D, 1e-3, new Random(43));
        double err = GradCheck.maxRelError(() -> {
            Tape.reset();
            Mat rho = e.proximity(g, g.oneHot(3), e.setting(control));
            return Ops.mse(att.forward(randomEmb(new Random(44)), g.embeddings(), rho, null).out, target);
        }, ps, 12, 4);
        assertTrue(err < 1e-5, "gradient (v2) : " + err);
    }
}
