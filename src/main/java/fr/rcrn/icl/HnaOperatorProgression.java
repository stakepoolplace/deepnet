package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;
import java.nio.file.*;

public final class HnaOperatorProgression {
    @FunctionalInterface interface Operation {
        double[] apply(double[] x);
        default Operation then(Operation right) { return x -> right.apply(apply(x)); }
    }

    private static double distance(double[] a,double[] b){
        double s=0;for(int j=0;j<a.length;j++){double d=a[j]-b[j];s+=d*d;}return Math.sqrt(s/a.length);
    }

    private static double[] sample(Random r,boolean outer){
        double[] x;double d;
        do{x=r.doubles(3,-1,1).toArray();d=Math.sqrt(HnaContinuousWorld.squared(x));}while(d==0||d>1);
        double radius=outer?r.nextDouble(.85,1):r.nextDouble(.15,.70);
        for(int j=0;j<3;j++)x[j]*=radius/d;
        return x;
    }

    private static Operation nonlinear(double c,int target,int cause){
        return x->{double[] y=x.clone();y[target]+=c*x[cause]*x[cause];return y;};
    }

    private static void test(){
        Mat a=Mat.of(new double[][]{{1,2,0,.2},{0,1,1,-.1},{0,0,1,.3},{0,0,0,1}});
        Mat b=Mat.of(new double[][]{{2,1,0,.1},{0,1,0,.4},{0,0,1,-.1},{0,0,0,1}});
        double[] x={.4,-.5,.8};
        if(distance(apply(Ops.matmul(b,a),x),apply(b,apply(a,x)))>1e-14)
            throw new AssertionError("Affine representation not closed");
        var p=nonlinear(1,0,1);
        var q=nonlinear(1,2,0);
        var composed=p.then(q);
        double finite=0;
        int[] coeff={1,-4,6,-4,1};
        for(int i=0;i<5;i++)finite+=coeff[i]*composed.apply(new double[]{0,i*.1,0})[2];
        if(Math.abs(finite-24*.0001)>1e-12||Math.abs(finite)<1e-5)
            throw new AssertionError("Expected degree-four term after composing quadratic shears");
        if(distance(p.then(q).apply(x),q.then(p).apply(x))<1e-4)
            throw new AssertionError("Fixture must depend on order");
        System.out.println("OPERATOR-02: affine closure and strict non-closure of quadratic family passed");
    }

    private static double[] apply(Mat matrix,double[] x){
        Mat y=Ops.matmul(matrix,Mat.of(new double[][]{{x[0]},{x[1]},{x[2]},{1}}));
        return Arrays.copyOf(y.v,3);
    }

    private static double[] exact(HnaContinuousWorld world,double[][] translations,int[] actions,double[] x){
        for(int a:actions){
            x=world.step(x,a);
            for(int j=0;j<3;j++)x[j]+=translations[a][j];
        }
        return x;
    }

    private static Mat generate(Hna net,int action,boolean affine){
        Mat scores=Ops.sliceRows(net.forward(new int[]{action,HcmtWorld.Q},null).logits(),1,2);
        var rows=new ArrayList<Mat>();
        for(int i=0;i<3;i++){
            int at=4*i;
            rows.add(affine?Ops.sliceCols(scores,at,at+4):
                    Ops.concatCols(List.of(Ops.sliceCols(scores,at,at+3),new Mat(1,1))));
        }
        rows.add(Mat.row(0,0,0,1));
        return Ops.concatRows(rows);
    }

    private static Mat output(Mat matrix,double[] x){
        return Ops.sliceRows(Ops.matmul(matrix,Mat.of(new double[][]{{x[0]},{x[1]},{x[2]},{1}})),0,3);
    }

    private static void update(Hna net,HnaContinuousWorld world,double[][] t,boolean affine,long seed,int step){
        Random r=new Random(seed*1583+step*19991L);
        net.params.zeroGrad();
        for(int i=0;i<6;i++){
            Tape.reset();
            int a=r.nextInt(6);
            double[] x=sample(r,false),y=exact(world,t,new int[]{a},x);
            Tape.backward(Ops.mse(output(generate(net,a,affine),x),Mat.of(new double[][]{{y[0]},{y[1]},{y[2]}})));
        }
        net.params.scaleGrad(1.0/6);
        net.params.clipGlobalNorm(1);
        net.params.adamStep(.001*Math.min(1,(step+1)/100.0));
        Tape.reset();
    }

    private static void report(Hna net,HnaFunctionPilot.Instrument data,double[][] t,boolean affine){
        System.out.println("panel,mode,n,correct,codes,all_four,rmse");
        Mat[] bank=new Mat[6];
        for(int a=0;a<6;a++){Tape.reset();bank[a]=generate(net,a,affine).detach();}
        for(String panel:List.of("primitive","held_generator_triple","held_radius","balanced_four")){
            int hit=0,all=0;
            double e=0;
            Random r=new Random(73117+panel.hashCode());
            for(int i=0;i<64;i++){
                var programs=panel.equals("balanced_four")?data.deep():data.held();
                int[] a=panel.equals("primitive")?new int[]{i%6}:programs.get(r.nextInt(programs.size())).actions();
                Tape.reset();
                Mat op=bank[a[0]];
                for(int j=1;j<a.length;j++)op=Ops.matmul(bank[a[j]],op);
                boolean admissible=true;
                for(int j=0;j<4;j++){
                    double[] x=sample(r,panel.equals("held_radius"));
                    double d=distance(apply(op,x),exact(data.world(),t,a,x));
                    e+=d*d;
                    if(d<=.075)hit++;else admissible=false;
                }
                if(admissible)all++;
            }
            System.out.printf(Locale.ROOT,"%s,%s,256,%d,64,%d,%.8f%n",panel,affine?"AFFINE":"LINEAR",hit,all,Math.sqrt(e/256));
        }
    }

    public static void main(String[] args)throws Exception{
        if(args.length==1&&args[0].equals("test")){test();return;}
        if(args.length!=5)throw new IllegalArgumentException("world seed affine output classpath-signature");
        long w=Long.parseLong(args[0]),seed=Long.parseLong(args[1]);
        boolean affine=Boolean.parseBoolean(args[2]);
        Path out=Path.of(args[3]);Files.createDirectories(out);
        String id="O1/"+args[0]+"/"+args[1]+"/"+args[2]+"/"+args[4];
        var data=HnaFunctionPilot.instrument(w);
        var net=new Hna(new Hna.Config(3,2,24,48,false,Hna.Exchange.FIXED),seed);
        var rng=new Random(w*149+577);
        double[][] t=new double[6][];
        for(int a=0;a<6;a++)t[a]=rng.doubles(3,-.24,.24).toArray();
        int start=0;
        for(int step:new int[]{1050,525}){
            Path p=out.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,net.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int i=start;i<1050;i++){
            update(net,data.world(),t,affine,seed,i);
            if((i+1)%525==0)HnaReinjectState.save(out.resolve("state-"+(i+1)+".bin"),id,net.params);
        }
        report(net,data,t,affine);
    }
}
