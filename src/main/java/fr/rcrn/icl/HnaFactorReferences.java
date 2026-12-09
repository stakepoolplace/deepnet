package fr.rcrn.icl;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;
import java.nio.file.*;
import java.util.*;

public final class HnaFactorReferences {
    static final int UPDATES=1200, BATCH=8;
    private static final int BITS=3, INPUTS=11;
    enum Arm { B1, B3, B3_SHARED, B4 }
    record Trial(int x,int a,int y,int b,int z) {}
    record Transition(int x,int a,int y) {}
    final ParamStore params=new ParamStore();
    final List<Mlp> networks;
    final Param router;
    final Arm arm;

    HnaFactorReferences(Arm arm,long seed) {
        this.arm=arm;
        Random r=new Random(seed);
        networks=switch (arm) {
            case B1 -> List.of(new Mlp(params,"dense",11,580,3,r));
            case B3 -> List.of(new Mlp(params,"out0",11,220,1,r),
                    new Mlp(params,"out1",11,220,1,r),new Mlp(params,"out2",11,220,1,r));
            case B3_SHARED -> List.of(new Mlp(params,"shared",14,540,1,r));
            case B4 -> List.of(new Mlp(params,"routed",12,48,1,r));
        };
        router=arm==Arm.B4?params.add(Param.normal("routes",24,3,.1,r)):null;
    }

    private static Mat bits(int x) { return Mat.row(x&1,(x>>1)&1,(x>>2)&1); }
    private static Mat one(int n,int j) { Mat a=new Mat(1,n);a.v[j]=1;return a; }
    private Mat scores(int x,int a) {
        Mat value=bits(x), action=one(8,a), dense=Ops.concatCols(List.of(value,action));
        if (arm==Arm.B1) return networks.getFirst().forward(dense);
        List<Mat> outputs=new ArrayList<>(3);
        for (int i=0;i<3;i++) {
            Mat features=switch (arm) {
                case B3 -> dense;
                case B3_SHARED -> Ops.concatCols(List.of(dense,one(3,i)));
                case B4 -> {
                    Mat distribution=Ops.softmaxRows(Ops.sliceRows(router,3*a+i,3*a+i+1));
                    Mat selected=Ops.matmul(distribution,Ops.transpose(value));
                    yield Ops.concatCols(List.of(selected,action,one(3,i)));
                }
                default -> throw new IllegalStateException();
            };
            outputs.add(networks.get(arm==Arm.B3?i:0).forward(features));
        }
        return Ops.concatCols(outputs);
    }

    private Mat loss(int x,int a,int y) {
        Mat logits=Ops.transpose(scores(x,a));
        return Ops.crossEntropyRows(Ops.concatCols(List.of(new Mat(3,1),logits)),new int[]{y&1,(y>>1)&1,(y>>2)&1});
    }

    private int predict(int x,int a) {
        Tape.reset();
        Mat logits=scores(x,a);
        int y=0;
        for(int i=0;i<3;i++) if(logits.v[i]>0) y|=1<<i;
        return y;
    }

    static boolean held(int world,int x) { return x==0||x==(world==0?5:3); }

    static List<Trial> support(HnaFactorPilot.World w,int world,String regime) {
        List<Trial> trials=new ArrayList<>();
        for(int x=0;x<8;x++)for(int a=0;a<8;a++)for(int b=0;b<8;b++){
            int y=w.apply(x,a), z=w.apply(y,b);
            if(!regime.equals("FULL")&&(held(world,x)||held(world,y)))continue;
            if(regime.equals("STRICT")&&held(world,z))continue;
            trials.add(new Trial(x,a,y,b,z));
        }
        return trials;
    }

    private static List<Transition> batch(List<Trial> support,long seed,int step) {
        Random random=new Random(seed*7211+step*8177);
        List<Transition> rows=new ArrayList<>(BATCH*2);
        for(int i=0;i<BATCH;i++){
            Trial t=support.get(random.nextInt(support.size()));
            rows.add(new Transition(t.x,t.a,t.y));
            rows.add(new Transition(t.y,t.b,t.z));
        }
        return rows;
    }

    private void update(List<Transition> rows,int step) {
        params.zeroGrad();
        for(Transition t:rows){
            Tape.reset();
            Tape.backward(loss(t.x,t.a,t.y));
        }
        params.scaleGrad(1.0/rows.size());
        params.clipGlobalNorm(1);
        params.adamStep(.001*Math.min(1,(step+1)/100.0));
        if(!params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static int[][] exposed(List<Trial> support,long seed) {
        int[][] t=new int[8][8];
        for(int[] row:t)Arrays.fill(row,-1);
        for(int step=0;step<UPDATES;step++)for(Transition row:batch(support,seed,step))t[row.a][row.x]=row.y;
        return t;
    }

    private static int[][] signed(int[][] exposed) {
        int[][] output=new int[8][8];
        for(int a=0;a<8;a++)for(int bit=0;bit<3;bit++){
            int count=0;
            for(int j=0;j<3;j++)for(int flip=0;flip<2;flip++){
                boolean okay=true;
                for(int x=0;x<8;x++)if(exposed[a][x]>=0&&bit(exposed[a][x],bit)!=(bit(x,j)^flip))okay=false;
                if(okay){
                    count++;
                    for(int x=0;x<8;x++)output[a][x]|=(bit(x,j)^flip)<<bit;
                }
            }
            if(count!=1)throw new IllegalStateException("Signed rule ambiguous");
        }
        return output;
    }

    private static int bit(int x,int j){return (x>>j)&1;}

    private static double[] affineFeatures(int x){return new double[]{1,bit(x,0),bit(x,1),bit(x,2)};}

    private static double[] fitAffine(int[] exposed,int outputBit) {
        double[][] system=new double[4][5];
        for(int x=0;x<8;x++)if(exposed[x]>=0){
            double[] f=affineFeatures(x);
            for(int i=0;i<4;i++){
                for(int j=0;j<4;j++)system[i][j]+=f[i]*f[j];
                system[i][4]+=f[i]*bit(exposed[x],outputBit);
            }
        }
        for(int i=0;i<4;i++){
            int pivot=i;
            for(int j=i+1;j<4;j++)if(Math.abs(system[j][i])>Math.abs(system[pivot][i]))pivot=j;
            if(Math.abs(system[pivot][i])<1e-10)return null;
            double[] tmp=system[i];system[i]=system[pivot];system[pivot]=tmp;
            double d=system[i][i];
            for(int k=i;k<5;k++)system[i][k]/=d;
            for(int j=0;j<4;j++)if(j!=i){
                double m=system[j][i];
                for(int k=i;k<5;k++)system[j][k]-=m*system[i][k];
            }
        }
        return Arrays.stream(system).mapToDouble(r->r[4]).toArray();
    }

    private static int[][] affine(int[][] exposed) {
        int[][] out=new int[8][8];
        for(int a=0;a<8;a++){
            double[][] c=new double[3][];
            for(int j=0;j<3;j++)c[j]=fitAffine(exposed[a],j);
            for(int x=0;x<8;x++){
                if(c[0]==null||c[1]==null||c[2]==null){out[a][x]=-1;continue;}
                double[] f=affineFeatures(x);
                for(int j=0;j<3;j++){
                    double y=0;for(int k=0;k<4;k++)y+=c[j][k]*f[k];
                    if(y>.5)out[a][x]|=1<<j;
                }
            }
        }
        return out;
    }

    private static void emit(String name,int world,String regime,long parameters,HnaFactorPilot.World w,int[][] prediction){
        int[][] n=new int[2][2], exact=new int[2][2], bits=new int[2][2], abstain=new int[2][2];
        for(int x=0;x<8;x++)for(int a=0;a<8;a++){
            int y=w.apply(x,a), p=prediction[a][x];
            int i=held(world,x)?1:0,j=held(world,y)?1:0;
            n[i][j]++;
            if(p<0)abstain[i][j]++;
            else{
                if(p==y)exact[i][j]++;
                bits[i][j]+=3-Integer.bitCount(p^y);
            }
        }
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)
            System.out.printf("%d,%s,%s,%d,%d,%d,%d,%d,%d,%d%n",34101+world,regime,name,parameters,i,j,n[i][j],exact[i][j],bits[i][j],abstain[i][j]);
    }

    public static void main(String[] args) throws Exception {
        if(args.length!=4)throw new IllegalArgumentException("world regime output signature");
        int world=Integer.parseInt(args[0]);
        String regime=args[1];
        long seed=17+world,stream=(34101+world)*351L+seed;
        var w=new HnaFactorPilot.World(34101+world);
        var support=support(w,world,regime);
        var exposed=exposed(support,stream);
        System.out.println("world,regime,arm,parameters,input_hold,output_hold,n,exact,bits,abstain");
        emit("B0",world,regime,0,w,exposed);
        emit("B2",world,regime,96,w,affine(exposed));
        emit("B6",world,regime,0,w,signed(exposed));
        Path out=Path.of(args[2]);
        Files.createDirectories(out);
        for(Arm arm:Arm.values()){
            var model=new HnaFactorReferences(arm,seed);
            String signature=String.join("/","E2REF",args[0],args[1],arm.name(),args[3]);
            Path state=out.resolve(arm+"-1200.bin"), midway=out.resolve(arm+"-600.bin");
            int start=0;
            if(Files.exists(state))start=HnaReinjectState.load(state,signature,model.params);
            else if(Files.exists(midway))start=HnaReinjectState.load(midway,signature,model.params);
            for(int step=start;step<UPDATES;step++){
                model.update(batch(support,stream,step),step);
                if(step+1==600||step+1==UPDATES)HnaReinjectState.save(step+1==UPDATES?state:midway,signature,model.params);
            }
            int[][] pred=new int[8][8];
            for(int a=0;a<8;a++)for(int x=0;x<8;x++)pred[a][x]=model.predict(x,a);
            emit(arm.name(),world,regime,model.params.count(),w,pred);
        }
        Tape.reset();
    }
}
