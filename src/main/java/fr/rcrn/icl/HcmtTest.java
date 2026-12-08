package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;

import java.util.*;

/**
 * Contrôles techniques de HCMT-01 (directive « Convergence architecturale », §19). Monde jouet interne {@link Hcmt.Toy} ; d'abord unités FOURNIES (PROVIDED,
 * information privilégiée), puis unités DÉCOUVERTES (SURPRISAL = N2 générique, règle conçue ; POLICY = N3, décision apprise par REINFORCE sur la cohérence d'exécution).
 * Ces contrôles vérifient le fonctionnement des mécanismes ; ils ne valident aucune hypothèse cognitive.
 */
public final class HcmtTest {
    static int ok = 0, ko = 0;
    static void check(String n, boolean c) { System.out.println((c ? "OK   " : "FAIL ") + n); if (c) ok++; else ko++; }
    static String f3(double x) { return String.format(Locale.ROOT, "%.3f", x); }
    static Hcmt.Cfg base(Hcmt.Toy w) { Hcmt.Cfg c = new Hcmt.Cfg(); c.V = w.V; return c; }
    static double[] train(Hcmt m, Hcmt.Toy w, int upd, long seed, int kmin, int kmax) { Random r = new Random(seed); double[] first = new double[Hcmt.COMP.length], last = new double[Hcmt.COMP.length];
        for (int s = 0; s < upd; s++) { List<Hcmt.In> b = new ArrayList<>(); for (int i = 0; i < 8; i++) b.add(w.gen(r, kmin, kmax, 0)); double[] comp = new double[Hcmt.COMP.length]; m.step(b, r, 3e-3 * Math.min(1, (s + 1) / 30.0), comp); double[] tgt = s < 20 ? first : s >= upd - 20 ? last : null; if (tgt != null) for (int k = 0; k < comp.length; k++) tgt[k] += comp[k] / (8 * 20); }
        double[] out = new double[2 * Hcmt.COMP.length]; System.arraycopy(first, 0, out, 0, first.length); System.arraycopy(last, 0, out, first.length, last.length); return out; }
    static boolean same(Mat a, Mat b, int r0, int r1) { for (int i = r0; i < r1; i++) for (int j = 0; j < a.c; j++) if (Math.abs(a.get(i, j) - b.get(i, j)) > 1e-9) return false; return true; }
    static boolean sameAll(Mat a, Mat b) { return a.r == b.r && same(a, b, 0, a.r); }
    static Hcmt.In copy(Hcmt.In e) { Hcmt.In f = new Hcmt.In(); f.tok = e.tok.clone(); f.from = e.from; f.ends = e.ends.clone(); f.state = e.state.clone(); f.answer = e.answer; f.ctx = e.ctx; f.offset = e.offset; return f; }
    static double auc(List<double[]> d) { d.sort(Comparator.comparingDouble(x -> x[0])); double rank = 0, np = 0, nn = 0; for (int i = 0; i < d.size(); i++) if (d.get(i)[1] > 0) { rank += i + 1; np++; } else nn++; return (rank - np * (np + 1) / 2) / Math.max(1, np * nn); }
    static double f1(boolean[] pred, boolean[] truth) { int tp = 0, fp = 0, fn = 0; for (int i = 0; i + 1 < truth.length; i++) { if (pred[i] && truth[i]) tp++; else if (pred[i]) fp++; else if (truth[i]) fn++; } return 2.0 * tp / Math.max(1, 2 * tp + fp + fn); }

    public static void main(String[] a) { long t0 = System.currentTimeMillis(); Hcmt.Toy w = new Hcmt.Toy(5, 10); Random rg = new Random(11);
        System.out.println("HCMT-01 contrôles techniques — monde jouet : " + w.words.length + " mots (2–3 lettres, sans préfixe), effets dans le groupe à 6 éléments ; vocabulaire " + w.V);

        // ---------------- 1. Transformer élémentaire
        { Hcmt.Cfg c = base(w); c.flat = true; c.wAns = 0; Hcmt m = new Hcmt(c, 1); double[] tr = train(m, w, 150, 1, 2, 4); check("1 Transformer élémentaire (plat) : la perte de prédiction du jeton suivant baisse (" + f3(tr[0]) + " → " + f3(tr[Hcmt.COMP.length]) + ")", tr[Hcmt.COMP.length] < tr[0] - 0.2); }

        // ---------------- 3/7. représentations conceptuelles, propagation ascendante (unités FOURNIES)
        Hcmt.Cfg cp = base(w); cp.seg1 = Hcmt.Seg.PROVIDED; Hcmt mp = new Hcmt(cp, 2); Hcmt.In e0 = w.gen(rg, 4, 4, 0);
        { Tape.reset(); Hcmt.R r = mp.fwd(e0, null, null); Hcmt.Level.Out o = r.outs.get(0); check("3 concepts construits : J = nombre d'unités fournies (" + o.J + " = 4), D = " + o.E.c, o.J == 4 && o.E.c == Hcmt.D);
            int k = 2, pos = -1, cnt = 0; for (int i = 0; i < e0.m(); i++) { if (o.slot[i] == k && pos < 0) pos = i; } Hcmt.In e1 = copy(e0); e1.tok[e1.from + pos] = (e1.tok[e1.from + pos] + 1) % w.A; Tape.reset(); Hcmt.R r1 = mp.fwd(e1, null, null); Hcmt.Level.Out o1 = r1.outs.get(0);
            check("7 ascendant : modifier un jeton de l'unité 2 change le concept 2 et pas les concepts 0–1 (E et C causaux)", same(o.E, o1.E, 0, k) && !same(o.E, o1.E, k, k + 1) && same(o.C, o1.C, 0, k) && !same(o.C, o1.C, k, k + 1)); }

        // ---------------- 4. REL au niveau conceptuel : invariance au décalage absolu
        { for (Hcmt.Pos p : Hcmt.Pos.values()) { Hcmt.Cfg c = base(w); c.pos0 = p; c.posL = p; Hcmt m = new Hcmt(c, 3); Hcmt.In e = w.gen(new Random(4), 4, 4, 0), f = copy(e); f.offset = 37; Tape.reset(); Hcmt.R r = m.fwd(e, null, null); Tape.reset(); Hcmt.R s = m.fwd(f, null, null);
                boolean inv = sameAll(r.outs.get(0).C, s.outs.get(0).C) && sameAll(r.ans, s.ans); check("4 position " + p + " : sorties " + (inv ? "invariantes" : "modifiées") + " par un décalage absolu de 37 (attendu : " + (p == Hcmt.Pos.ABS ? "modifiées" : "invariantes") + ")", inv == (p != Hcmt.Pos.ABS)); }
            double[][][] f = Hcmt.RelPos.causal(20); boolean ok4 = true; for (int i = 0; i < 20; i++) for (int j = 0; j <= i; j++) { int cntc = 0; for (int b = 0; b < Hcmt.NB; b++) cntc += f[b][i][j] > 0 ? 1 : 0; if (cntc != 1 || f[Hcmt.RelPos.bucket(i - j)][i][j] != 1) ok4 = false; } check("4 REL : chaque paire causale (i ≥ j) a exactement une classe de distance, fonction de i − j seulement", ok4); }

        // ---------------- 5. récupération associative REL au niveau conceptuel
        { Hcmt.Cfg c = base(w); c.assoc = true; Hcmt m = new Hcmt(c, 5); Hcmt.In e = w.gen(new Random(6), 5, 5, 0); Tape.reset(); Hcmt.R r = m.fwd(e, null, null); Hcmt.Level.Out o = r.outs.get(0); Hcmt.In other = w.gen(new Random(7), 5, 5, 0); Tape.reset(); Mat row = m.fwd(other, null, null).outs.get(0).E; Mat repl = Ops.constant(new double[][] { row.copyOfRow(3) });
            Hcmt.Interv iv = new Hcmt.Interv(); iv.ovLevel = 0; iv.ovIdx = 1; iv.ovRow = repl; Tape.reset(); Hcmt.Level.Out oa = m.fwd(e, null, iv).outs.get(0);
            check("5 associatif : remplacer le concept 1 change la lecture associative des concepts ≥ 1 et pas celle du concept 0 (causal)", same(o.assocR, oa.assocR, 0, 1) && !same(o.assocR, oa.assocR, 1, o.J));
            Map<String, Double> g = m.gradNorms(e, 4, "lv1.assoc"); check("5 associatif : la perte de réponse envoie un gradient aux paramètres associatifs (" + f3(g.get("lv1.assoc")) + ")", g.get("lv1.assoc") > 1e-8); }

        // ---------------- 6. composition TREE
        { Hcmt.Tree t = mp.lv[0].tree; Mat u1 = Hcmt.lnc(Ops.constant(new double[][] { rnd(rg) })), u2 = Hcmt.lnc(Ops.constant(new double[][] { rnd(rg) })), u3 = Hcmt.lnc(Ops.constant(new double[][] { rnd(rg) })), u4 = Hcmt.lnc(Ops.constant(new double[][] { rnd(rg) }));
            Tape.reset(); Mat uu = t.comp(u1, u2), uc = t.comp(u1, t.comp(u2, u3)), cu = t.comp(t.comp(u1, u2), u3), cc = t.comp(t.comp(u1, u2), t.comp(u3, u4)); boolean shp = true; for (Mat x : new Mat[] { uu, uc, cu, cc }) { double mu = 0, v = 0; for (double y : x.v) mu += y / Hcmt.D; for (double y : x.v) v += (y - mu) * (y - mu) / Hcmt.D; if (x.r != 1 || x.c != Hcmt.D || Math.abs(mu) > 1e-6 || Math.abs(v - 1) > 1e-3) shp = false; }
            check("6 TREE : unité∘unité, unité∘composé, composé∘unité, composé∘composé → vecteurs du même espace (1 × D, normalisés)", shp);
            List<Mat> xs = Arrays.asList(u1, u2, u3, u4); Mat a1 = t.tree(xs, 0, 4, null), a2 = t.tree(xs, 0, 4, null); Mat gL = t.comp(t.comp(t.comp(u1, u2), u3), u4); check("6 TREE : parenthésage équilibré déterministe ; un parenthésage différent (peigne gauche) donne une autre représentation avant entraînement", sameAll(a1, a2) && !sameAll(a1, gL)); }

        // ---------------- 8. communication descendante (intervention causale)
        { Hcmt.Cfg c = base(w); c.td = true; Hcmt m = new Hcmt(c, 8); Hcmt.In e = w.gen(new Random(9), 4, 4, 0); Tape.reset(); Hcmt.R r = m.fwd(e, null, null); Hcmt.Level.Out o = r.outs.get(0); int firstSlot1 = 0; while (o.slot[firstSlot1] == 0) firstSlot1++;
            Hcmt.Interv iv = new Hcmt.Interv(); iv.ovLevel = 0; iv.ovIdx = 0; iv.ovRow = Hcmt.lnc(Ops.constant(new double[][] { rnd(rg) })); Tape.reset(); Hcmt.R s = m.fwd(e, null, iv); int t1 = e.from + firstSlot1;
            check("8 descendant : modifier le concept 0 change les prédictions des jetons des segments ≥ 1 (ligne " + t1 + "…) mais pas celles des jetons du segment 0 ni du préfixe", same(r.l0, s.l0, 0, t1) && !same(r.l0, s.l0, t1, r.l0.r));
            Hcmt.Interv no = new Hcmt.Interv(); no.noTd = true; Tape.reset(); Hcmt.R z = m.fwd(e, null, no); check("8 descendant : suppression du descendant → les prédictions de jetons changent (influence mesurable)", !sameAll(r.l0, z.l0));
            Map<String, Double> g = m.gradNorms(e, 0, "lv1.", "td."); check("8 descendant : la perte de jetons envoie un gradient au niveau conceptuel via le descendant (lv1 " + f3(g.get("lv1.")) + ", td " + f3(g.get("td.")) + ")", g.get("lv1.") > 1e-8 && g.get("td.") > 1e-8); }

        // ---------------- 9. prédiction propre à chaque niveau (concept suivant, EMA) et conséquences
        { Hcmt.Cfg c = base(w); c.wConcept = 1; c.wConsL = 1; c.wCons0 = 1; c.emaTarget = true; Hcmt m = new Hcmt(c, 10); m.initEma(); double[] tr = train(m, w, 200, 10, 3, 5); int L = Hcmt.COMP.length;
            check("9 niveau 0 : conséquences élémentaires apprises (" + f3(tr[1]) + " → " + f3(tr[L + 1]) + ")", tr[L + 1] < tr[1]);
            check("9 niveau 1 : prédiction contrastive du concept suivant (cible EMA) — la perte baisse (" + f3(tr[2]) + " → " + f3(tr[L + 2]) + ") [baisse ≠ émergence de concepts]", tr[L + 2] < tr[2]);
            check("9 niveau 1 : prédiction des conséquences fonctionnelles des concepts (" + f3(tr[3]) + " → " + f3(tr[L + 3]) + ")", tr[L + 3] < tr[3]); }

        // ---------------- 10. gradients par composante ; segmentation apprise (pas le défaut de SEG-03)
        { Hcmt.Cfg c = base(w); c.seg1 = Hcmt.Seg.LEARNED; c.wConcept = 1; c.wConsL = 1; c.wComp = 1; Hcmt m = new Hcmt(c, 12); Hcmt.In e = w.gen(new Random(13), 4, 4, 0); String[] pr = { "s0.", "head0", "lv1.st", "lv1.bnd", "ans" };
            StringBuilder sb = new StringBuilder(); boolean gOk = true; Map<String, Map<String, Double>> G = new LinkedHashMap<>();
            for (int k : new int[] { 0, 2, 3, 4, 5 }) { Map<String, Double> g = m.gradNorms(e, k, pr); G.put(Hcmt.COMP[k], g); sb.append(" ").append(Hcmt.COMP[k]).append(g.toString().replace(" ", "")); }
            System.out.println("     normes de gradient :" + sb);
            gOk = G.get("tok").get("lv1.st") == 0 && G.get("tok").get("s0.") > 0 && G.get("concept").get("lv1.st") > 0 && G.get("consL").get("lv1.st") > 0 && G.get("ans").get("s0.") > 0;
            check("10 gradients : jetons → niveau 0 seulement (sans descendant) ; concept/conséquences/réponse → niveau 1 ; réponse → niveau 0 (ascendant)", gOk);
            check("10 segmentation apprise : la frontière (lv1.bnd) reçoit un gradient des pertes conceptuelle (" + f3(G.get("concept").get("lv1.bnd")) + "), de conséquence (" + f3(G.get("consL").get("lv1.bnd")) + "), de réponse (" + f3(G.get("ans").get("lv1.bnd")) + ") et de compression", G.get("concept").get("lv1.bnd") > 0 && G.get("consL").get("lv1.bnd") > 0 && G.get("ans").get("lv1.bnd") > 0 && G.get("comp").get("lv1.bnd") > 0); }

        // ---------------- 11/12. causalité temporelle et absence de fuite (unités découvertes)
        for (Hcmt.Seg sg : new Hcmt.Seg[] { Hcmt.Seg.LEARNED, Hcmt.Seg.SURPRISAL, Hcmt.Seg.POLICY }) { Hcmt.Cfg c = base(w); c.seg1 = sg; c.td = true; c.tdSeg = sg == Hcmt.Seg.LEARNED; Hcmt m = new Hcmt(c, 14); boolean caus = true, leak = true;
            for (int it = 0; it < 8; it++) { Hcmt.In e = w.gen(new Random(100 + it), 4, 5, 0); Tape.reset(); Hcmt.R r = m.fwd(e, null, null); int i = 2 + new Random(it).nextInt(e.m() - 3); int t = e.from + i; Hcmt.In f = copy(e); for (int u = t; u < f.n() - 1; u++) f.tok[u] = new Random(it * 7 + u).nextInt(w.A); Tape.reset(); Hcmt.R s = m.fwd(f, null, null);
                if (!same(r.l0, s.l0, 0, t)) caus = false; for (int q = 0; q < i - 1; q++) if (r.ends1[q] != s.ends1[q]) caus = false;
                Hcmt.In g = copy(e); for (int q = 0; q < g.ends.length; q++) g.ends[q] = new Random(it + q).nextBoolean(); Tape.reset(); Hcmt.R z = m.fwd(g, null, null); if (!sameAll(r.l0, z.l0) || !sameAll(r.ans, z.ans)) leak = false; }
            check("11 causalité (" + sg + ", descendant actif" + (c.tdSeg ? ", descendant vers la segmentation" : "") + ") : modifier les jetons ≥ t ne change ni les prédictions < t ni les frontières antérieures", caus);
            check("12 absence de fuite (" + sg + ") : les frontières vraies (privilégiées) n'influencent aucune sortie", leak); }

        // ---------------- 13/16. neutralisation et contournement
        { Hcmt.Cfg c = base(w); Hcmt m = new Hcmt(c, 16); train(m, w, 150, 16, 2, 4); List<Hcmt.In> eps = new ArrayList<>(); Random r = new Random(17); for (int i = 0; i < 60; i++) eps.add(w.gen(r, 2, 4, 0));
            Hcmt.Interv iv = new Hcmt.Interv(); iv.neutral = new boolean[] { true }; Set<String> outs = new HashSet<>(); int changed = 0; for (Hcmt.In e : eps) { Tape.reset(); Mat a0 = m.fwd(e, null, null).ans; Tape.reset(); Mat a1 = m.fwd(e, null, iv).ans; outs.add(Arrays.toString(Arrays.stream(a1.v).map(x -> Math.round(x * 1e6) / 1e6).toArray())); if (!sameAll(a0, a1)) changed++; }
            check("13 neutralisation du niveau 1 : la réponse change (" + changed + "/60 épisodes)", changed > 30);
            check("16 contournement structurel impossible : niveau conceptuel neutralisé → réponse identique pour tous les épisodes (" + outs.size() + " sortie(s) distincte(s))", outs.size() == 1);
            double bi = m.bypassIndex(eps); check("16 indice de contournement mesuré (part des réponses inchangées sous neutralisation) = " + f3(bi), bi >= 0 && bi <= 1); }

        // ---------------- 14. transplantation
        { Tape.reset(); Hcmt.R r = mp.fwd(e0, null, null); Hcmt.Level.Out o = r.outs.get(0); Hcmt.Interv idv = new Hcmt.Interv(); idv.ovLevel = 0; idv.ovIdx = 1; idv.ovRow = Ops.constant(new double[][] { o.E.copyOfRow(1) }); Tape.reset(); Hcmt.R s = mp.fwd(e0, null, idv);
            Hcmt.Interv iv = new Hcmt.Interv(); iv.ovLevel = 0; iv.ovIdx = 1; iv.ovRow = Ops.constant(new double[][] { o.E.copyOfRow(3) }); Tape.reset(); Hcmt.R t = mp.fwd(e0, null, iv);
            check("14 transplantation : vecteur identique → sorties identiques ; vecteur d'un autre concept → concepts ≥ 1 modifiés, concept 0 intact", sameAll(r.ans, s.ans) && sameAll(o.C, s.outs.get(0).C) && same(o.C, t.outs.get(0).C, 0, 1) && !same(o.C, t.outs.get(0).C, 1, 2)); }

        // ---------------- 15. effondrement
        { Hcmt.Cfg c = base(w); c.wTok = 0; c.wAns = 0; c.wVar = 1; Hcmt m = new Hcmt(c, 18); double[] tr = train(m, w, 120, 18, 3, 5); int L = Hcmt.COMP.length; List<double[]> vs = new ArrayList<>(); Random r = new Random(19); for (int i = 0; i < 40; i++) { Tape.reset(); Hcmt.Level.Out o = m.fwd(w.gen(r, 3, 5, 0), null, null).outs.get(0); for (int j = 0; j < o.J; j++) vs.add(o.E.copyOfRow(j)); }
            double[] cs = Hcmt.collapseStats(vs); check("15 anti-effondrement : la pénalité de variance baisse (" + f3(tr[6]) + " → " + f3(tr[L + 6]) + ") ; écart-type moyen/dim " + f3(cs[0]) + ", cosinus moyen " + f3(cs[1]), tr[L + 6] < tr[6] && cs[0] > 0.3); }

        // ---------------- 17. niveaux supplémentaires, paramètres propres ou partagés
        { Hcmt.Cfg c = base(w); c.levels = 3; c.segUp = Hcmt.Seg.FIXED; c.fixedW = 2; c.wConcept = 1; Hcmt m = new Hcmt(c, 20); Hcmt.In e = w.gen(new Random(21), 8, 8, 0); Tape.reset(); Hcmt.R r = m.fwd(e, new Random(1), null); Tape.reset(); Mat l = m.loss(e, new Random(1), null); Tape.backward(l);
            check("17 trois niveaux instanciés et exécutés : J = " + r.outs.get(0).J + " → " + r.outs.get(1).J + " → " + r.outs.get(2).J + ", perte finie, gradients finis", r.outs.size() == 3 && r.outs.get(2).J < r.outs.get(1).J && r.outs.get(1).J < r.outs.get(0).J && Double.isFinite(l.scalar()) && m.ps.allFinite());
            Hcmt.Cfg cs = c.copy(); cs.share = true; Hcmt ms = new Hcmt(cs, 20); Tape.reset(); Hcmt.R rs = ms.fwd(e, new Random(1), null); check("17 paramètres partagés entre niveaux conceptuels (" + ms.params() + " contre " + m.params() + " propres) : même instance, plongement de niveau distinct, exécution à 3 niveaux", ms.lv[1] == ms.lv[0] && ms.lv[2] == ms.lv[0] && ms.params() < m.params() && rs.outs.size() == 3);
            Hcmt.Cfg c3 = c.copy(); c3.segUp = Hcmt.Seg.SURPRISAL; Hcmt m3 = new Hcmt(c3, 22); Tape.reset(); Hcmt.R r3 = m3.fwd(e, null, null); check("17 niveaux ≥ 2 avec segmentation générique par surprise conceptuelle (N2 au niveau des concepts) : " + r3.outs.get(0).J + " → " + r3.outs.get(1).J + " → " + r3.outs.get(2).J, r3.outs.size() == 3); }

        // ---------------- 2. proposition des unités (découvertes) : N2 générique, N3 intégré
        { Hcmt.Cfg c = base(w); c.seg1 = Hcmt.Seg.SURPRISAL; c.wAns = 0; Hcmt m = new Hcmt(c, 24); train(m, w, 400, 24, 2, 5); List<double[]> d = new ArrayList<>(); double fs = 0; Random r = new Random(25);
            for (int it = 0; it < 80; it++) { Hcmt.In e = w.gen(r, 3, 5, 0); Tape.reset(); Hcmt.R rr = m.fwd(e, null, null); double[] all = Hcmt.surprisal(rr.l0, e.tok); for (int i = 0; i + 1 < e.m(); i++) d.add(new double[] { all[e.from + i], e.ends[i] ? 1 : 0 }); fs += f1(rr.ends1, e.ends) / 80; }
            double au = auc(d); check("2 N2 générique (surprise du niveau 0, règle conçue, causale) : AUC des frontières " + f3(au) + ", F1 " + f3(fs) + " — découverte sans frontière fournie", au > 0.8);
            Hcmt.Cfg cn = c.copy(); cn.seg1 = Hcmt.Seg.POLICY; Hcmt mn = new Hcmt(cn, 24); Hcmt.copyParams(m, mn); List<Double> rew = new ArrayList<>(); Random rp = new Random(26);
            for (int s = 0; s < 250; s++) { List<Hcmt.In> b = new ArrayList<>(); for (int i = 0; i < 16; i++) b.add(w.gen(rp, 3, 5, 0)); rew.add(mn.policyStep(b, w, rp, 3e-3)); }
            double r0 = rew.subList(0, 25).stream().mapToDouble(x -> x).average().getAsDouble(), r1 = rew.subList(225, 250).stream().mapToDouble(x -> x).average().getAsDouble(); double fn = 0; for (int it = 0; it < 80; it++) { Hcmt.In e = w.gen(r, 3, 5, 0); Tape.reset(); fn += f1(mn.fwd(e, null, null).ends1, e.ends) / 80; }
            check("2 N3 intégré (décision de coupure apprise par REINFORCE ; récompense = cohérence d'exécution, jamais les frontières) : récompense " + f3(r0) + " → " + f3(r1) + ", F1 des frontières " + f3(fn), r1 > r0 + 0.05);
            // unités découvertes → validation fonctionnelle → bibliothèque → niveau conceptuel
            Hcmt.UnitLib lib = new Hcmt.UnitLib(); int vN = 0, vT = 0, pN = 0, pT = 0; Random rv = new Random(27);
            for (int it = 0; it < 100; it++) { Hcmt.In e = w.gen(rv, 3, 5, 0); Tape.reset(); boolean[] en = mn.fwd(e, null, null).ends1; boolean[] v = Hcmt.validateSegments(e, en, w); int st = 0, j = 0; for (int i = 0; i < e.m(); i++) { if (!en[i] && i < e.m() - 1) continue; lib.observe(e.tok, e.from + st, e.from + i + 1, v[j]); if (v[j]) vN++; vT++; j++; st = i + 1; }
                boolean[] pv = Hcmt.validateSegments(e, e.ends, w); for (boolean b : pv) { if (b) pN++; pT++; } }
            check("2/validation : segments découverts (N3) valides " + f3(vN / (double) vT) + " ; unités fournies valides " + f3(pN / (double) pT) + " ; unités validées en bibliothèque : " + lib.nValidated() + " (lexique : " + w.words.length + ")", pN == pT && lib.nValidated() > 0);
            Hcmt.Cfg cu = c.copy(); cu.wAns = 1; cu.wConsL = 1; Hcmt mu = new Hcmt(cu, 24); Hcmt.copyParams(m, mu); double[] tr = train(mu, w, 60, 28, 2, 4); int L = Hcmt.COMP.length; check("2 apprentissage conjoint avec unités DÉCOUVERTES (N2) : pertes finies, réponse " + f3(tr[4]) + " → " + f3(tr[L + 4]), Double.isFinite(tr[L + 4]) && mu.ps.allFinite()); }

        // ---------------- réutilisation directe d'AbsNet.HLevel (compatibilité ABS-01)
        { Hcmt.Cfg c = base(w); c.legacyHLevel = true; c.wConsL = 1; c.wConcept = 1; Hcmt m = new Hcmt(c, 33); Hcmt.In e = w.gen(new Random(34), 4, 4, 0); Tape.reset(); Hcmt.R r = m.fwd(e, null, null); Map<String, Double> g = m.gradNorms(e, 4, "hl1.", "s0.");
            check("HLevel d'origine réutilisé comme niveau 1 (option) : J = " + r.outs.get(0).J + ", gradients réponse → HLevel " + f3(g.get("hl1.")) + ", → niveau 0 " + f3(g.get("s0.")), r.outs.get(0).J == 4 && g.get("hl1.") > 0 && g.get("s0.") > 0);
            Hcmt.Cfg cl = c.copy(); cl.seg1 = Hcmt.Seg.LEARNED; Hcmt ml = new Hcmt(cl, 35); Map<String, Double> gl = ml.gradNorms(e, 3, "hl1.bnd"); check("HLevel d'origine, frontières LEARNED : la perte de conséquence atteint la frontière (" + f3(gl.get("hl1.bnd")) + ")", gl.get("hl1.bnd") > 0); }

        // ---------------- projections conceptuelles contextualisées (§11)
        { Hcmt.ContextProj pj; fr.rcrn.neural.ad.ParamStore ps = new fr.rcrn.neural.ad.ParamStore(); Random r = new Random(30); pj = new Hcmt.ContextProj(ps, "cp", 4, r); fr.rcrn.neural.Embedding ctxE = new fr.rcrn.neural.Embedding(ps, "ctx", 2, Hcmt.D, r);
            double[][] A = new double[3][], B = new double[3][]; for (int i = 0; i < 3; i++) { A[i] = rnd(r); B[i] = rnd(r); } List<Mat> items = new ArrayList<>(); int[][] att = new int[9][]; int q = 0;
            for (int x = 0; x < 3; x++) for (int y = 0; y < 3; y++) { double[] v = new double[Hcmt.D]; double[] nz = rnd(r); for (int d = 0; d < Hcmt.D; d++) v[d] = A[x][d] + B[y][d] + 0.3 * nz[d]; items.add(Hcmt.lnc(Ops.constant(new double[][] { v }))); att[q++] = new int[] { x, y }; }
            Mat C = Ops.concatRows(items).detach(); double[] before = C.v.clone();
            for (int s = 0; s < 300; s++) { ps.zeroGrad(); for (int k = 0; k < 2; k++) { Tape.reset(); Mat V = pj.view(C, ctxE.lookup(k)); Mat S = Ops.scale(Ops.matmul(V, Ops.transpose(V)), 1.0 / (Hcmt.D * 0.1)); double[][] T = new double[9][9]; for (int i = 0; i < 9; i++) { int n = 0; for (int j = 0; j < 9; j++) if (j != i && att[i][k] == att[j][k]) n++; for (int j = 0; j < 9; j++) if (j != i && att[i][k] == att[j][k]) T[i][j] = 1.0 / n; }
                    double[][] mk = new double[9][9]; for (int i = 0; i < 9; i++) mk[i][i] = -1e9; Tape.backward(Ops.softCrossEntropyRows(Ops.add(S, Ops.constant(mk)), T)); } ps.scaleGrad(0.5); ps.clipGlobalNorm(1.0); ps.adamStep(3e-3); }
            double[] sim = new double[4]; for (int k = 0; k < 2; k++) { Tape.reset(); Mat V = pj.view(C, ctxE.lookup(k)); double sa = 0, sb = 0; int na = 0, nb = 0; for (int i = 0; i < 9; i++) for (int j = 0; j < 9; j++) { if (i == j) continue; double s = 0; for (int d = 0; d < Hcmt.D; d++) s += V.get(i, d) * V.get(j, d) / Hcmt.D; if (att[i][0] == att[j][0] && att[i][1] != att[j][1]) { sa += s; na++; } if (att[i][1] == att[j][1] && att[i][0] != att[j][0]) { sb += s; nb++; } } sim[2 * k] = sa / na; sim[2 * k + 1] = sb / nb; }
            check("11 projections contextuelles : identité du concept inchangée ; contexte 0 rapproche les concepts partageant la propriété A (" + f3(sim[0]) + " > " + f3(sim[1]) + "), contexte 1 ceux partageant B (" + f3(sim[3]) + " > " + f3(sim[2]) + ")", Arrays.equals(before, C.v) && sim[0] > sim[1] && sim[3] > sim[2]);
            Hcmt.Cfg c = base(w); c.ctxProj = true; Hcmt m = new Hcmt(c, 31); Hcmt.In e = w.gen(new Random(32), 4, 4, 0); e.ctx = 0; Hcmt.In f = copy(e); f.ctx = 1; Tape.reset(); Hcmt.Level.Out o0 = m.fwd(e, null, null).outs.get(0); Tape.reset(); Hcmt.Level.Out o1 = m.fwd(f, null, null).outs.get(0);
            check("11 projections contextuelles intégrées au niveau 1 (option) : même identité E, vues Ev différentes selon le contexte", sameAll(o0.E, o1.E) && !sameAll(o0.Ev, o1.Ev)); }

        // ---------------- déclenchement conditionnel de la réorganisation (§8)
        { Hcmt.ReorgTrigger tg = new Hcmt.ReorgTrigger(0.5, 0.15, 5, 0.1); for (int i = 0; i < 100; i++) tg.observe(0.1, false, true); boolean calm = !tg.shouldReorganize(); tg.setReference(); for (int i = 0; i < 60; i++) tg.observe(0.6, false, true); boolean jump = tg.shouldReorganize() && tg.reason.contains("changement_environnement");
            Hcmt.ReorgTrigger tc = new Hcmt.ReorgTrigger(0.5, 0.15, 5, 0.1); for (int i = 0; i < 10; i++) tc.observe(0.1, i % 2 == 0, true); boolean contr = tc.shouldReorganize() && tc.reason.contains("contradictions");
            check("8(dir.) déclenchement conditionnel : bibliothèque satisfaisante → pas de réorganisation ; changement de l'environnement / contradictions → déclenchée (raisons : « " + tg.reason + " », « " + tc.reason + " »)", calm && jump && contr); }

        System.out.println("TOTAL ok=" + ok + " echecs=" + ko + " secs=" + (System.currentTimeMillis() - t0) / 1000); }
    static double[] rnd(Random r) { double[] v = new double[Hcmt.D]; for (int i = 0; i < v.length; i++) v[i] = r.nextGaussian(); return v; }
}
