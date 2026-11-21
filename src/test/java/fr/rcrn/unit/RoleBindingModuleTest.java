package fr.rcrn.unit;

import static org.junit.jupiter.api.Assertions.*;

import fr.rcrn.evaluation.CestMetrics;
import fr.rcrn.neural.*;
import fr.rcrn.neural.ad.*;
import fr.rcrn.reasoning.CestReasoner;
import fr.rcrn.world.cest.*;
import fr.rcrn.world.cest.BindingGenerator.Cell;
import fr.rcrn.world.cest.BindingGenerator.Role;

import java.util.*;

import org.junit.jupiter.api.Test;

/** Module RB : gradients (différences finies), séparation contenu / structure, mécanisme de transfert (noms remplacés, relation inversée), couverture. */
public class RoleBindingModuleTest {

    static CestConfig rbConfig(long seed, boolean raw) {
        CestConfig c = new CestConfig();
        c.variant = CestConfig.Variant.A_INITIAL;
        c.d = 8; c.hidden = 16; c.heads = 2; c.seed = seed;
        c.zoom = true; c.recursive = true; c.activeSet = true; c.goalAttention = true;
        c.roleBinding = true; c.roleRawTokens = raw; c.roleDim = 6; c.roleSlots = 3;
        return c;
    }

    private static void openGate(CestModel m) {
        for (Param p : m.ps.all()) if (p.name.equals("rb.gate")) for (int i = 0; i < p.v.length; i++) p.v[i] = 0.3 + 0.01 * i;
    }

    private static Param param(ParamStore ps, String name) {
        for (Param p : ps.all()) if (p.name.equals(name)) return p;
        throw new IllegalStateException(name);
    }

    @Test
    public void testRequiresZoomAndGoalAttention() {
        CestConfig c = new CestConfig();
        c.d = 8; c.hidden = 16; c.heads = 2;
        c.roleBinding = true;
        assertThrows(IllegalArgumentException.class, () -> new CestModel(c));
    }

    @Test
    public void testNewParametersAreLastAndDoNotChangeEarlierDraws() {
        CestConfig off = rbConfig(5, true);
        off.roleBinding = false;
        CestModel a = new CestModel(off), b = new CestModel(rbConfig(5, true));
        List<Param> pa = a.ps.all(), pb = b.ps.all();
        assertTrue(pb.size() > pa.size());
        for (int i = 0; i < pa.size(); i++) {
            assertEquals(pa.get(i).name, pb.get(i).name);
            assertArrayEquals(pa.get(i).v, pb.get(i).v, 0.0, pa.get(i).name);
        }
        for (int i = pa.size(); i < pb.size(); i++) assertTrue(pb.get(i).name.startsWith("rb."), pb.get(i).name);
    }

    @Test
    public void testFiniteDifferencesMatchWithRoleBinding() {
        for (boolean raw : new boolean[] { true, false }) {
            CestModel m = new CestModel(rbConfig(11, raw));
            openGate(m);
            CestReasoner rr = new CestReasoner(m);
            List<CestSession> ss = new ArrayList<>();
            ss.add(CestSession.single(BindingGenerator.testCell(Cell.MIXED, 1, Set.of()).get(0)));
            ss.add(CestSession.single(new CestGenerator(5).implicitTemp(CestGenerator.Surface.TRAIN, 2, false, false)));
            for (CestSession s : ss) {
                double e = GradCheck.maxRelError(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)), m.ps, 8, 3);
                assertTrue(e < 1e-4, "raw=" + raw + " : erreur relative des gradients " + e);
            }
        }
    }

    @Test
    public void testEveryRbParameterReceivesAFiniteGradient() {
        CestModel m = new CestModel(rbConfig(13, true));
        openGate(m);
        CestReasoner rr = new CestReasoner(m);
        m.ps.zeroGrad();
        List<CestScenario> eps = BindingGenerator.testCell(Cell.MIXED, 8, Set.of());
        for (CestScenario s : eps) { Tape.reset(); Tape.backward(CestReasoner.sessionLoss(rr.runSession(CestSession.single(s), CestReasoner.Mode.TRAIN, true, false))); }
        assertTrue(m.ps.allFinite());
        for (Param p : m.ps.all()) {
            if (!p.name.startsWith("rb.")) continue;
            double sum = 0;
            for (double x : p.g) sum += Math.abs(x);
            if (p.name.endsWith(".b") ) continue;   // biais : peuvent rester nuls (symétrie du softmax)
            assertTrue(sum > 0, p.name + " : gradient nul");
        }
    }

    /** a_f ne dépend que du mot de relation et des indicateurs du graphe : on remplace sujet, valeur, unité et domaine, a_f est EXACTEMENT identique. */
    @Test
    public void testRoleAssignmentIsIndependentOfContent() {
        CestModel m = new CestModel(rbConfig(17, true));
        openGate(m);
        CestReasoner rr = new CestReasoner(m);
        CestScenario base = BindingGenerator.episode(new Random(3), "T", "GESTION_STATION", List.of("BUS", "TRAIN_TGV", "TRAM"), 1, Role.LOCATE);
        rr.run(base, null, CestReasoner.Mode.FREE, false);
        Mat a0 = rr.lastBinding.assign;
        List<String> ids0 = rr.lastBindingIds;
        // mêmes prédicats, mêmes positions, mêmes relations ; autres sujets, valeurs, unités, domaine
        CestScenario other = new CestScenario("T", "ORGANISER_VOYAGE", base.goalConcept, "EXPR_X");
        Map<String, String> ren = Map.of("BUS", "LIVRAISON_CLIENT", "TRAIN_TGV", "RAMASSAGE_COURSIER", "TRAM", "FERMETURE_MAGASIN");
        for (CestFact f : base.facts) other.facts.add(new CestFact(ren.get(f.subject), f.predicate, CestVocabulary.num(7), "UNIT_KG", f.value));
        CestScenario other2 = new CestScenario("T", "ORGANISER_VOYAGE", base.goalConcept, ren.get(base.goalSubject));
        other2.facts.addAll(other.facts);
        other2.answerFact = base.answerFact;
        other2.gold.addAll(base.gold);
        rr.run(other2, null, CestReasoner.Mode.FREE, false);
        Mat a1 = rr.lastBinding.assign;
        assertEquals(ids0, rr.lastBindingIds);
        assertArrayEquals(a0.v, a1.v, 0.0, "affectation de rôle indépendante du contenu");
        // et elle dépend bien du prédicat : en permutant les prédicats, les lignes changent
        CestScenario sw = new CestScenario("T", base.domain, base.goalConcept, base.goalSubject);
        for (CestFact f : base.facts) sw.facts.add(new CestFact(f.subject, f.predicate.equals("HAS_ID") ? "ARRIVES_AT" : "HAS_ID", f.valueConcept, f.unitConcept, f.value));
        sw.answerFact = base.answerFact;
        sw.gold.addAll(base.gold);
        rr.run(sw, null, CestReasoner.Mode.FREE, false);
        assertFalse(Arrays.equals(a0.v, rr.lastBinding.assign.v));
    }

    /** Séparabilité du score de la mémoire : gammaR = 0 => ne dépend plus du prédicat ; gammaE = 0 => ne dépend plus du sujet. */
    @Test
    public void testScoreSeparatesStructureAndContent() {
        ParamStore ps = new ParamStore();
        CestConfig c = rbConfig(1, true);
        RoleBinder rb = new RoleBinder(ps, 8, c, new Random(4));
        Random r = new Random(9);
        Mat pred1 = rnd(r, 4, 8), pred2 = rnd(r, 4, 8), subj1 = rnd(r, 4, 8), subj2 = rnd(r, 4, 8), flags = new Mat(4, 4), goalT = rnd(r, 1, 8), goalS = rnd(r, 1, 8);
        param(ps, "rb.gammaR").v[0] = 0.0;
        assertArrayEquals(rb.bind(pred1, flags, subj1, goalT, goalS).scores.v, rb.bind(pred2, flags, subj1, goalT, goalS).scores.v, 1e-12);
        param(ps, "rb.gammaR").v[0] = 1.0;
        param(ps, "rb.gammaE").v[0] = 0.0;
        assertArrayEquals(rb.bind(pred1, flags, subj1, goalT, goalS).scores.v, rb.bind(pred1, flags, subj2, goalT, goalS2(r)).scores.v, 1e-12);
    }

    private static Mat goalS2(Random r) { return rnd(r, 1, 8); }

    private static Mat rnd(Random r, int n, int d) {
        Mat m = new Mat(n, d);
        for (int i = 0; i < m.v.length; i++) m.v[i] = r.nextGaussian();
        return m;
    }

    /**
     * Mécanisme de transfert, sans entraînement : on règle À LA MAIN les paramètres de la voie structure pour que le prédicat HAS_ID occupe le rôle 0 et ARRIVES_AT le rôle 1
     * (et que l'objectif demande le rôle correspondant). La mémoire retrouve alors le bon fait pour 2 à 6 entités ; REMPLACER les entités (vecteurs tout autres) ne change rien
     * (les poids de rôle sont identiques) ; INVERSER l'objectif change la réponse. Ce test établit que le mécanisme PEUT exprimer la liaison et qu'elle est indépendante des noms ;
     * que l'apprentissage la trouve est mesuré par le banc, pas ici.
     */
    @Test
    public void testHandSetMechanismTransfersAcrossEntitiesAndInverts() {
        ParamStore ps = new ParamStore();
        CestConfig c = rbConfig(1, true);
        c.roleDim = 4; c.roleSlots = 2;
        RoleBinder rb = new RoleBinder(ps, 8, c, new Random(4));
        for (Param p : ps.all()) Arrays.fill(p.v, 0.0);
        param(ps, "rb.gammaR").v[0] = 1.0;
        param(ps, "rb.gammaE").v[0] = 1.0;
        // prédicats = vecteurs de base e0 (HAS_ID) et e1 (ARRIVES_AT) ; objectifs = e2 (IDENTIFY), e3 (LOCATE)
        Param pw = param(ps, "rb.pred.W"), ro = param(ps, "rb.role.W"), gw = param(ps, "rb.goal.W"), go = param(ps, "rb.demand.W"), ew = param(ps, "rb.ent.W");
        pw.v[0 * 4 + 0] = 4; pw.v[1 * 4 + 1] = 4;                // [8 x 4]
        ro.v[0 * 2 + 0] = 4; ro.v[1 * 2 + 1] = 4;                // [4 x 2]
        gw.v[2 * 4 + 0] = 4; gw.v[3 * 4 + 1] = 4;
        go.v[0 * 2 + 0] = 4; go.v[1 * 2 + 1] = 4;
        for (int i = 0; i < 4; i++) ew.v[i * 4 + i] = 1;       // projection d'entité : les 4 premières coordonnées
        Random r = new Random(21);
        for (int trial = 0; trial < 40; trial++) {
            int n = 2 + r.nextInt(5);
            Role role = r.nextBoolean() ? Role.IDENTIFY : Role.LOCATE;
            int target = r.nextInt(n);
            Mat[] ent = new Mat[n];
            for (int e = 0; e < n; e++) { ent[e] = rnd(r, 1, 8); for (int j = 0; j < 4; j++) ent[e].v[j] *= 3; }
            Mat pred = new Mat(2 * n, 8), subj = new Mat(2 * n, 8), flags = new Mat(2 * n, 4);
            for (int e = 0; e < n; e++) for (int q = 0; q < 2; q++) {
                int row = 2 * e + q;
                pred.v[row * 8 + q] = 1.0;
                System.arraycopy(ent[e].v, 0, subj.v, row * 8, 8);
            }
            Mat goalTok = new Mat(1, 8);
            goalTok.v[role == Role.IDENTIFY ? 2 : 3] = 1.0;
            Mat goalSubj = ent[target];
            RoleBinder.Binding b = rb.bind(pred, flags, subj, goalTok, goalSubj);
            int want = 2 * target + (role == Role.IDENTIFY ? 0 : 1);
            assertEquals(want, argmax(b.weights.v), "essai " + trial);
            // noms remplacés : toutes les entités changent (le mécanisme ne dépend que de l'égalité des vecteurs d'entité)
            Mat[] ent2 = new Mat[n];
            for (int e = 0; e < n; e++) { ent2[e] = rnd(r, 1, 8); for (int j = 0; j < 4; j++) ent2[e].v[j] *= 3; }
            Mat subj2 = new Mat(2 * n, 8);
            for (int e = 0; e < n; e++) for (int q = 0; q < 2; q++) System.arraycopy(ent2[e].v, 0, subj2.v, (2 * e + q) * 8, 8);
            RoleBinder.Binding b2 = rb.bind(pred, flags, subj2, goalTok, ent2[target]);
            assertEquals(want, argmax(b2.weights.v), "noms remplacés, essai " + trial);
            assertArrayEquals(b.assign.v, b2.assign.v, 0.0);
            // relation inversée : l'autre rôle est demandé, la réponse change
            Mat inv = new Mat(1, 8);
            inv.v[role == Role.IDENTIFY ? 3 : 2] = 1.0;
            RoleBinder.Binding b3 = rb.bind(pred, flags, subj, inv, goalSubj);
            assertEquals(2 * target + (role == Role.IDENTIFY ? 1 : 0), argmax(b3.weights.v), "relation inversée, essai " + trial);
            assertNotEquals(want, argmax(b3.weights.v));
        }
    }

    private static int argmax(double[] v) {
        int b = 0;
        for (int i = 1; i < v.length; i++) if (v[i] > v[b]) b = i;
        return b;
    }

    /** Déterminisme : deux modèles identiques, mêmes pertes et mêmes décisions. */
    @Test
    public void testDeterminism() {
        double[] l = new double[2];
        for (int q = 0; q < 2; q++) {
            CestModel m = new CestModel(rbConfig(19, true));
            openGate(m);
            CestReasoner rr = new CestReasoner(m);
            Tape.reset();
            l[q] = CestReasoner.sessionLoss(rr.runSession(CestSession.single(BindingGenerator.testCell(Cell.MIXED, 1, Set.of()).get(0)), CestReasoner.Mode.TRAIN, true, false)).v[0];
        }
        assertEquals(l[0], l[1], 0.0);
    }

    /** Petit entraînement de fumée : la perte baisse et rien n'explose (la qualité de l'apprentissage est mesurée par le banc, pas ici). */
    @Test
    public void testTinyTrainingReducesLossAndStaysFinite() {
        CestConfig c = rbConfig(23, true);
        c.d = 16; c.hidden = 32; c.heads = 2; c.roleDim = 8; c.roleSlots = 3;
        CestModel m = new CestModel(c);
        List<CestSession> ses = BindingGenerator.trainSessions(1, 60);
        List<ModelTrainer.Sample> samples = new ArrayList<>();
        CestReasoner rr = new CestReasoner(m);
        for (CestSession s : ses) samples.add(() -> CestReasoner.sessionLoss(rr.runSession(s, CestReasoner.Mode.TRAIN, true, false)));
        ModelTrainer.History h = ModelTrainer.train(m.ps, samples, 4, 8, 3e-3, 5.0, 23, null, 2, null);
        assertTrue(h.allFinite);
        assertTrue(h.epochLoss.get(h.epochLoss.size() - 1) < h.epochLoss.get(0), "la perte baisse : " + h.epochLoss);
        assertTrue(CestMetrics.evaluate(m, ses.subList(0, 10), true, false).episodes == 10);
    }
}
