package fr.rcrn.icl;

import fr.rcrn.neural.Linear;
import fr.rcrn.neural.ad.*;

import java.nio.file.Path;
import java.util.*;

public final class HnaGroupCalibration {
    record Example(int target, double[][] groups, int pooled, int[] ablated) {}
    record Fit(ParamStore store,Linear transform) {}
    private static double[] subset(double[][] source,int mask){
        double[] pooled=new double[source[0].length];
        for(int i=0;i<source.length;i++)if((mask&(1<<i))!=0)
            for(int j=0;j<pooled.length;j++)pooled[j]+=source[i][j]/Integer.bitCount(mask);
        return pooled;
    }
    private static Fit fit(int out,long seed){
        var store=new ParamStore();
        return new Fit(store,new Linear(store,"read",16,out,new Random(seed)));
    }
    private static Linear calibrate(List<Example> train,int mask){
        Fit fit=fit(12,17237L+mask);
        for(int step=0;step<600;step++){
            fit.store.zeroGrad();
            for(int i=0;i<12;i++){
                var ex=train.get((step*12+i)%train.size());
                Tape.reset();
                Tape.backward(Ops.crossEntropy(fit.transform.forward(Mat.row(subset(ex.groups,mask))),ex.target));
            }
            fit.store.scaleGrad(1.0/12);
            fit.store.adamStep(.01);
        }
        return fit.transform;
    }
    private static Linear adapter(List<Example> train,int from,int to){
        Fit fit=fit(16,19001+from*3+to);
        for(int step=0;step<600;step++){
            fit.store.zeroGrad();
            for(int i=0;i<12;i++){
                var e=train.get((step*12+i)%train.size());
                Tape.reset();
                Tape.backward(Ops.mse(fit.transform.forward(Mat.row(e.groups[from])),Mat.row(e.groups[to])));
            }
            fit.store.scaleGrad(1.0/12);
            fit.store.adamStep(.01);
        }
        return fit.transform;
    }
    private static List<Example> panel(HnaReinject net,HcmtWorld w){
        var data=new ArrayList<Example>();
        for(int state=0;state<HcmtWorld.NS;state++)for(int word=0;word<w.words.length;word++){
            Tape.reset();
            Mat x=Ops.concatRows(List.of(net.code(state),net.model.tokens.lookup(w.words[word])));
            var original=net.model.forwardUnits(x,null);
            double[][] groups=new double[3][];
            for(int i=0;i<3;i++)groups[i]=original.groups()[i].copyOfRow(x.r-1);
            int pooled=HnaReinject.argmax(Mat.row(original.logits().copyOfRow(x.r-1)));
            int[] ablated=new int[3];
            for(int i=0;i<3;i++){
                Tape.reset();
                var changed=net.model.forwardUnits(x.detach(),new Hna.Intervention(0,i,-1,null));
                ablated[i]=HnaReinject.argmax(Mat.row(changed.logits().copyOfRow(x.r-1)));
            }
            data.add(new Example(w.apply(w.wordF[word],state),groups,pooled,ablated));
        }
        return data;
    }
    private static int classify(Linear head,double[] x){Tape.reset();return HnaReinject.argmax(head.forward(Mat.row(x)));}
    public static void main(String[] args)throws Exception{
        var w=new HcmtWorld(31101);
        var net=new HnaReinject(HnaReinject.Train.R3,7);
        String signature=String.join("/","E0","R3","31101","7",args[1],HnaReinject.N3.toString());
        if(HnaReinjectState.load(Path.of(args[0]),signature,net.model.params)!=2400)throw new IllegalStateException();
        var snapshot=net.model.params.snapshot();
        var rows=panel(net,w);
        Collections.shuffle(rows,new Random(41423));
        var train=rows.subList(0,72);var test=rows.subList(72,96);
        System.out.println("mode,source,consumer,n,exact");
        System.out.printf("G0,7,pool,24,%d%n",test.stream().filter(e->e.pooled==e.target).count());
        var heads=new HashMap<Integer,Linear>();
        for(int mask=1;mask<=7;mask++){
            Linear head=calibrate(train,mask);
            heads.put(mask,head);
            int hits=0,historical=0;
            for(var e:test){
                double[] x=subset(e.groups,mask);
                if(classify(head,x)==e.target)hits++;
                Tape.reset();
                if(HnaReinject.argmax(net.model.answer.forward(net.model.readNorm.forward(Mat.row(x))))==e.target)historical++;
            }
            System.out.printf("G1_HISTORICAL,%d,pool,24,%d%n",mask,historical);
            System.out.printf("%s,%d,calibrated,24,%d%n",Integer.bitCount(mask)==1?"G2":"G3",mask,hits);
        }
        for(int from=0;from<3;from++){
            int index=from;
            System.out.printf("G4,%d,pool,24,%d%n",from,test.stream().filter(e->e.ablated[index]==e.target).count());
            for(int to=0;to<3;to++)if(from!=to){
                var map=adapter(train,from,to);
                var head=heads.get(1<<to);
                int raw=0,adapted=0;
                for(var e:test){
                    if(classify(head,e.groups[from])==e.target)raw++;
                    Tape.reset();
                    var mapped=map.forward(Mat.row(e.groups[from])).v;
                    if(classify(head,mapped)==e.target)adapted++;
                }
                System.out.printf("G5,%d,%d,24,%d%nG6,%d,%d,24,%d%n",from,to,adapted,from,to,raw);
            }
        }
        var values=net.model.params.snapshot();
        for(int i=0;i<values.size();i++)if(!Arrays.equals(values.get(i),snapshot.get(i)))throw new AssertionError("Group weights changed");
    }
}
