package fr.rcrn.neural;

import fr.rcrn.neural.ad.Param;

import com.fasterxml.jackson.databind.ObjectMapper;

import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.TreeSet;
import java.util.List;

/** Sauvegarde / restauration d'un CestModel (configuration + paramètres nommés), avec les mêmes contrôles que ModelSerializer. */
public final class CestModelSerializer {
    private CestModelSerializer() { }

    public static final class Dto {
        public CestConfig config;
        public List<String> names = new ArrayList<>();
        public List<int[]> shapes = new ArrayList<>();
        public List<double[]> values = new ArrayList<>();
        public List<String> reasoningTokens = new ArrayList<>();
    }

    public static void save(CestModel m, File f) throws IOException {
        Dto d = new Dto();
        d.config = m.cfg;
        d.reasoningTokens = new ArrayList<>(new TreeSet<>(m.reasoningTokens));
        for (Param p : m.ps.all()) { d.names.add(p.name); d.shapes.add(new int[] { p.r, p.c }); d.values.add(p.v.clone()); }
        if (f.getParentFile() != null) f.getParentFile().mkdirs();
        new ObjectMapper().writeValue(f, d);
    }

    public static CestModel load(File f) throws IOException {
        Dto d = new ObjectMapper().readValue(f, Dto.class);
        CestModel m = new CestModel(d.config);
        List<Param> ps = m.ps.all();
        if (ps.size() != d.names.size()) throw new IOException("nombre de paramètres différent : " + ps.size() + " attendus, " + d.names.size() + " lus");
        for (int i = 0; i < ps.size(); i++) {
            Param p = ps.get(i);
            if (!p.name.equals(d.names.get(i))) throw new IOException("paramètre inattendu : " + d.names.get(i));
            if (p.r != d.shapes.get(i)[0] || p.c != d.shapes.get(i)[1] || d.values.get(i).length != p.v.length) throw new IOException("forme incompatible : " + p.name);
            for (double x : d.values.get(i)) if (Double.isNaN(x) || Double.isInfinite(x)) throw new IOException("valeur non finie dans " + p.name);
            System.arraycopy(d.values.get(i), 0, p.v, 0, p.v.length);
        }
        if (d.reasoningTokens != null) m.reasoningTokens.addAll(d.reasoningTokens);
        return m;
    }
}
