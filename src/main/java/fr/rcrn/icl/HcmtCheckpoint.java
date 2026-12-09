package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.io.*;
import java.lang.reflect.Field;
import java.nio.file.*;
import java.security.MessageDigest;
import java.util.*;

/**
 * Sauvegarde COMPLÈTE optionnelle d'un entraînement HCMT (directive V21 « deuxième audit Codex », §9), pour les campagnes de recherche.
 * Contenu :
 * <ul>
 *   <li>paramètres, gradients et moments d'Adam ; compteur global de ParamStore, lu par réflexion sans modifier la classe ;</li>
 *   <li>gel (liste et valeurs de référence) ; horloge locale et âges locaux ;</li>
 *   <li>EMA (récursive), banque contrastive, mémoire de stabilité ;</li>
 *   <li>base de la politique N3, compteurs de repli et de composition ;</li>
 *   <li>état de la boucle : prochaine mise à jour, exemples, flux aléatoire externe sérialisé ;</li>
 *   <li>état du générateur d'épisodes : régime PH avec réservoirs et générateur séparé, tampon SEQR ;</li>
 *   <li>instantané du contrôle GEL_VERIF ;</li>
 *   <li>configuration (signature réflexive de Cfg), arguments et propriétés hcmt.* ;</li>
 *   <li>provenance : classpath et empreinte SHA-256 des classes fr/rcrn des répertoires du classpath.</li>
 * </ul>
 * Format : sérialisation Java filtrée, même schéma de classes ; ce n'est pas un format portable.
 * Compatibilité : les anciens fichiers de poids (.bin, saveParams/loadParams) sont inchangés ; le fichier complet est un fichier distinct (.full).
 * Adapté de l'outil isolé de Codex `OptimizerStateDiagnostics.Model` (instantané du 2026-12-08), avec l'état de la boucle et la provenance en plus.
 */
public final class HcmtCheckpoint implements Serializable {
    private static final long serialVersionUID = 1L;
    public static final int FORMAT = 1;

    static final Field CLOCK;
    static { try { CLOCK = ParamStore.class.getDeclaredField("step"); CLOCK.setAccessible(true); } catch (Exception e) { throw new ExceptionInInitializerError(e); } }
    static int clock(ParamStore ps) { try { return CLOCK.getInt(ps); } catch (Exception e) { throw new IllegalStateException(e); } }
    static void clock(ParamStore ps, int t) { try { CLOCK.setInt(ps, t); } catch (Exception e) { throw new IllegalStateException(e); } }

    /** état d'un ParamStore : valeurs, m1, m2, gradients, topologie des alias, horloge globale. */
    static final class Store implements Serializable {
        private static final long serialVersionUID = 1L;
        String[] names; int[] rows, cols, aliases; double[][][] vals; double[][] grads; int clock;
        Store(ParamStore ps) { int n = ps.all().size(); names = new String[n]; rows = new int[n]; cols = new int[n]; aliases = new int[n]; vals = new double[n][][]; grads = new double[n][];
            IdentityHashMap<Param, Integer> ids = new IdentityHashMap<>();
            for (int i = 0; i < n; i++) { Param p = ps.all().get(i); names[i] = p.name; rows[i] = p.r; cols[i] = p.c; aliases[i] = ids.computeIfAbsent(p, k -> ids.size()); vals[i] = AdamState.save(p); grads[i] = p.g.clone(); }
            clock = clock(ps); }
        void restore(ParamStore ps) { Store lay = new Store(ps);
            if (!Arrays.equals(names, lay.names) || !Arrays.equals(rows, lay.rows) || !Arrays.equals(cols, lay.cols) || !Arrays.equals(aliases, lay.aliases)) throw new IllegalArgumentException("topologie de paramètres incompatible");
            for (int i = 0; i < names.length; i++) { AdamState.restore(ps.all().get(i), vals[i]); System.arraycopy(grads[i], 0, ps.all().get(i).g, 0, grads[i].length); }
            clock(ps, clock); }
    }

    /** état complet d'un modèle Hcmt (EMA récursive). */
    static final class ModelState implements Serializable {
        private static final long serialVersionUID = 1L;
        String config; Store ps; ModelState ema; List<double[]> bank; Map<String, double[]> stab; double policyBase; long fallback; long[] compose;
        int[] frozen; List<double[]> frozenVal; boolean localClock, suspend; int[] localIndex, localAges, freezeIndex, freezeAges;
        ModelState(Hcmt m) { config = signature(m); ps = new Store(m.ps); ema = m.ema == null ? null : new ModelState(m.ema);
            bank = new ArrayList<>(); for (double[] b : m.bank) bank.add(b.clone()); stab = new TreeMap<>(); m.stabMem.forEach((k, v) -> stab.put(k, v.clone()));
            policyBase = m.policyBase; fallback = m.upFallback; compose = new long[m.lv.length + 1]; for (int i = 0; i < m.lv.length; i++) compose[i] = m.lv[i].tree.compose; if (m.treeF != null) compose[m.lv.length] = m.treeF.compose;
            frozen = m.frozen.stream().mapToInt(p -> indexOf(m.ps, p)).toArray(); frozenVal = new ArrayList<>(); for (double[] v : m.frozenVal) frozenVal.add(v.clone());
            localClock = m.localAdamClock; localIndex = m.localAge.keySet().stream().mapToInt(p -> indexOf(m.ps, p)).toArray(); localAges = m.localAge.values().stream().mapToInt(i -> i).toArray();
            suspend = m.suspendAdam; freezeIndex = m.ageAtFreeze.keySet().stream().mapToInt(p -> indexOf(m.ps, p)).toArray(); freezeAges = m.ageAtFreeze.values().stream().mapToInt(i -> i).toArray(); }
        void restore(Hcmt m) { if (!config.equals(signature(m))) throw new IllegalArgumentException("configuration différente");
            ps.restore(m.ps); if ((ema == null) != (m.ema == null)) throw new IllegalArgumentException("présence de l'EMA différente (initEma avant restauration)"); if (ema != null) ema.restore(m.ema);
            m.bank.clear(); for (double[] b : bank) m.bank.add(b.clone()); m.stabMem.clear(); stab.forEach((k, v) -> m.stabMem.put(k, v.clone()));
            m.policyBase = policyBase; m.upFallback = fallback; for (int i = 0; i < m.lv.length; i++) m.lv[i].tree.compose = compose[i]; if (m.treeF != null) m.treeF.compose = compose[m.lv.length];
            m.frozen.clear(); for (int i : frozen) m.frozen.add(m.ps.all().get(i)); m.frozenVal.clear(); for (double[] v : frozenVal) m.frozenVal.add(v.clone());
            m.localAdamClock = localClock; m.localAge.clear(); for (int i = 0; i < localIndex.length; i++) m.localAge.put(m.ps.all().get(localIndex[i]), localAges[i]);
            m.suspendAdam = suspend; m.ageAtFreeze.clear(); for (int i = 0; i < freezeIndex.length; i++) m.ageAtFreeze.put(m.ps.all().get(freezeIndex[i]), freezeAges[i]); Tape.reset(); }
    }

    static int indexOf(ParamStore ps, Param p) { List<Param> a = ps.all(); for (int i = 0; i < a.size(); i++) if (a.get(i) == p) return i; throw new IllegalStateException("paramètre absent du ParamStore : " + p.name); }
    static String signature(Hcmt m) { StringBuilder s = new StringBuilder(); Field[] fs = Hcmt.Cfg.class.getDeclaredFields(); Arrays.sort(fs, Comparator.comparing(Field::getName));
        for (Field f : fs) { if (java.lang.reflect.Modifier.isStatic(f.getModifiers())) continue; try { f.setAccessible(true); Object v = f.get(m.cfg); s.append(f.getName()).append('=').append(v != null && v.getClass().isArray() ? Arrays.deepToString(new Object[] { v }) : v).append(';'); } catch (Exception e) { throw new IllegalStateException(e); } }
        return s.toString(); }

    // ---------------------------------------------------------------- contenu
    public final int format = FORMAT;
    public final String created = java.time.OffsetDateTime.now().toString();
    /** arguments de HcmtRun : cond, unités, monde, graine, maj, every, types. */
    public String[] args;
    /** propriétés système hcmt.* au moment de la sauvegarde. */
    public TreeMap<String, String> props = new TreeMap<>();
    public String classpath, classesSha256;
    ModelState model;
    /** prochaine mise à jour à exécuter (= nombre de maj déjà faites). */
    public int nextStep; public long examples; public int nb; public double[] comp;
    /** flux aléatoire externe de la boucle (java.util.Random est sérialisable : état exact). */
    Random loopRandom;
    /** générateur d'épisodes : régime PH (réservoirs + générateur séparé) et tampon SEQR. */
    Serializable phases; ArrayList<ArrayList<Hcmt.In>> seqrBuffer;
    /** instantané GEL_VERIF (indices et états valeurs/moments au moment du gel). */
    int[] gelIdx; List<double[][]> gelState;

    public static HcmtCheckpoint capture(Hcmt m, String[] args, int nextStep, long examples, int nb, double[] comp, Random r, Serializable phases, List<List<Hcmt.In>> buffer, List<Param> gelP, List<double[][]> gelS) {
        HcmtCheckpoint c = new HcmtCheckpoint(); c.args = args.clone(); for (String k : System.getProperties().stringPropertyNames()) if (k.startsWith("hcmt.")) c.props.put(k, System.getProperty(k));
        c.classpath = System.getProperty("java.class.path"); c.classesSha256 = classesDigest(c.classpath);
        c.model = new ModelState(m); c.nextStep = nextStep; c.examples = examples; c.nb = nb; c.comp = comp.clone(); c.loopRandom = deepCopy(r); c.phases = phases == null ? null : deepCopy(phases);
        c.seqrBuffer = new ArrayList<>(); for (List<Hcmt.In> l : buffer) c.seqrBuffer.add(new ArrayList<>(l)); c.seqrBuffer = deepCopy(c.seqrBuffer);
        c.gelIdx = gelP.stream().mapToInt(p -> indexOf(m.ps, p)).toArray(); c.gelState = new ArrayList<>(); for (double[][] s : gelS) { double[][] t = new double[s.length][]; for (int i = 0; i < s.length; i++) t[i] = s[i].clone(); c.gelState.add(t); }
        return c; }

    public void restoreModel(Hcmt m) { model.restore(m); }
    public Random loopRandom() { return deepCopy(loopRandom); }
    public Object phases() { return phases == null ? null : deepCopy(phases); }
    public List<List<Hcmt.In>> seqrBuffer() { List<List<Hcmt.In>> out = new ArrayList<>(); for (ArrayList<Hcmt.In> l : deepCopy(seqrBuffer)) out.add(l); return out; }
    public List<Param> gelParams(Hcmt m) { List<Param> l = new ArrayList<>(); for (int i : gelIdx) l.add(m.ps.all().get(i)); return l; }
    public List<double[][]> gelState() { return deepCopy(new ArrayList<>(gelState)); }
    /** vérifie que les arguments de reprise coïncident (le nombre total de maj et la fréquence d'évaluation compris). */
    public void checkArgs(String[] a) { if (!Arrays.equals(args, a)) throw new IllegalArgumentException("arguments de reprise différents : " + Arrays.toString(args) + " vs " + Arrays.toString(a)); }
    /** identité bit à bit de l'état modèle + boucle (hors provenance et date). */
    public byte[] stateBytes() { return bytes(new Object[] { model, nextStep, examples, nb, comp, loopRandom, phases, seqrBuffer, gelIdx, gelState }); }

    public void save(String path) throws IOException { Path tmp = Paths.get(path + ".tmp"); try (ObjectOutputStream o = new ObjectOutputStream(new BufferedOutputStream(Files.newOutputStream(tmp)))) { o.writeObject(this); } Files.move(tmp, Paths.get(path), StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE); }
    public static HcmtCheckpoint load(String path) throws IOException, ClassNotFoundException {
        try (ObjectInputStream i = new ObjectInputStream(new BufferedInputStream(Files.newInputStream(Paths.get(path))))) {
            i.setObjectInputFilter(ObjectInputFilter.Config.createFilter("fr.rcrn.icl.HcmtCheckpoint*;fr.rcrn.icl.Hcmt$In;fr.rcrn.icl.HcmtRun$Phases;java.base/*;!*"));
            HcmtCheckpoint c = (HcmtCheckpoint) i.readObject(); if (c.format != FORMAT) throw new IOException("format " + c.format + " non pris en charge"); return c; } }

    @SuppressWarnings("unchecked") static <T> T deepCopy(T o) { try (ObjectInputStream i = new ObjectInputStream(new ByteArrayInputStream(bytes(o)))) { return (T) i.readObject(); } catch (IOException | ClassNotFoundException e) { throw new IllegalStateException(e); } }
    static byte[] bytes(Object o) { try { ByteArrayOutputStream b = new ByteArrayOutputStream(); try (ObjectOutputStream s = new ObjectOutputStream(b)) { s.writeObject(o); } return b.toByteArray(); } catch (IOException e) { throw new UncheckedIOException(e); } }

    /** empreinte SHA-256 des fichiers .class sous fr/rcrn de chaque RÉPERTOIRE du classpath (les jars sont identifiés par chemin et taille). */
    public static String classesDigest(String cp) { try { MessageDigest md = MessageDigest.getInstance("SHA-256");
            for (String e : cp.split(File.pathSeparator)) { Path p = Paths.get(e); md.update(e.getBytes()); if (Files.isDirectory(p)) { Path root = p.resolve("fr/rcrn"); if (!Files.isDirectory(root)) continue; List<Path> fs; try (var st = Files.walk(root)) { fs = st.filter(Files::isRegularFile).sorted().toList(); }
                    for (Path f : fs) { md.update(p.relativize(f).toString().getBytes()); md.update(Files.readAllBytes(f)); } }
                else if (Files.isRegularFile(p)) md.update(Long.toString(Files.size(p)).getBytes()); }
            return HexFormat.of().formatHex(md.digest()); } catch (Exception ex) { return "indisponible:" + ex; } }
}
