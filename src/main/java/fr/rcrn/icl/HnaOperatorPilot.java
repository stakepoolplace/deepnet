package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.nio.file.*;
import java.util.*;

public final class HnaOperatorPilot {
    static final int UPDATES = 900, BATCH = 6, ACTIONS = 6;
    private static final int COUNT = 64;
    final Hna model;

    HnaOperatorPilot(long seed) {
        model = new Hna(new Hna.Config(3, 2, 24, 48, false, Hna.Exchange.FIXED), seed);
    }

    /** Coefficients are produced by N3. Only primitive input/output consequences supervise them. */
    Mat primitive(int action) {
        Mat scores = model.forward(new int[]{action,HcmtWorld.Q},null).logits();
        Mat row = Ops.sliceRows(scores,1,2);
        return Ops.concatRows(List.of(Ops.sliceCols(row,0,3),Ops.sliceCols(row,3,6),Ops.sliceCols(row,6,9)));
    }

    static Mat then(Mat first,Mat second) { return Ops.matmul(second,first); }
    static Mat apply(Mat operator,double[] x) { return Ops.matmul(Mat.row(x),Ops.transpose(operator)); }

    private static double[] sample(Random r, boolean outer) {
        double[] x = r.doubles(3,-1,1).toArray();
        double radii = Math.sqrt(HnaContinuousWorld.squared(x));
        while(radii==0 || radii>1){
            x=r.doubles(3,-1,1).toArray();
            radii=Math.sqrt(HnaContinuousWorld.squared(x));
        }
        double norm=outer?r.nextDouble(.85,1):r.nextDouble(.15,.70);
        for(int j=0;j<3;j++)x[j]*=norm/radii;
        return x;
    }

    private void update(HnaContinuousWorld w,long seed,int step){
        Random r=new Random(seed*1583+step*19991L);
        model.params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            int action=r.nextInt(ACTIONS);
            double[] x=sample(r,false);
            Tape.reset();
            Tape.backward(Ops.mse(apply(primitive(action),x),Mat.row(w.step(x,action))));
        }
        model.params.scaleGrad(1.0/BATCH);
        model.params.clipGlobalNorm(1);
        model.params.adamStep(.001*Math.min(1,(step+1)/100.0));
        if(!model.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static double squared(double[] a,double[] b){
        double result=0;
        for(int i=0;i<3;i++){double d=a[i]-b[i];result+=d*d;}
        return result/3;
    }

    private static Mat construct(Mat[] bank,int[] a,boolean right){
        if(a.length==4)return then(then(bank[a[0]],bank[a[1]]),then(bank[a[2]],bank[a[3]]));
        if(a.length==3)return right?then(bank[a[0]],then(bank[a[1]],bank[a[2]]))
                :then(then(bank[a[0]],bank[a[1]]),bank[a[2]]);
        return bank[a[0]];
    }

    private record Case(int[] program,int[] reverse,double[][] arguments) {}

    private static List<Case> panel(HnaContinuousWorld w,List<HnaFunctionPilot.Program> programs, String name,int length,boolean outer){
        Random r = new Random(23310+name.hashCode());
        var cases=new ArrayList<Case>();
        for(int tries=0;cases.size()<COUNT&&tries<10000;tries++){
            int[] a=programs.get(r.nextInt(programs.size())).actions();
            int[] reverse=new int[a.length];
            for(int j=0;j<a.length;j++)reverse[j]=a[a.length-1-j];
            if(a.length!=length)throw new IllegalStateException("Bad panel length");
            double[][] xs=new double[4][];
            boolean separates=false;
            for(int j=0;j<4;j++){
                double[] x=sample(r,outer);xs[j]=x;
                double[] exact=HnaFunctionPilot.exact(w,x,a);
                separates |= Math.sqrt(squared(exact,HnaFunctionPilot.exact(w,x,reverse)))>.15
                        && Math.sqrt(squared(exact,w.step(x,a[0])))>.15;
            }
            if(separates)cases.add(new Case(a,reverse,xs));
        }
        if(cases.size()!=COUNT)throw new IllegalStateException("Insufficient discriminating cases");
        return cases;
    }

    private void evaluate(long world,HnaFunctionPilot.Instrument source){
        Mat[] bank=new Mat[ACTIONS];
        for(int a=0;a<ACTIONS;a++){Tape.reset();bank[a]=primitive(a).detach();}
        System.out.println("world,panel,arm,n,correct,codes,all_four,rmse,construct_calls,reuse_calls");
        for(String name:List.of("held_operator","held_radius","balanced_four")){
            int length=name.equals("balanced_four")?4:3;
            var panel=panel(source.world(),length==4?source.deep():source.held(),name,length,name.equals("held_radius"));
            for(String arm:List.of("PRODUCT_LEFT","PRODUCT_RIGHT","SEQUENTIAL","REVERSED","CONSTITUENT")){
                double total=0;int correct=0,all=0;
                for(Case c:panel){
                    Tape.reset();
                    var code=switch(arm){
                        case "PRODUCT_LEFT"->construct(bank,c.program,false).detach();
                        case "PRODUCT_RIGHT"->construct(bank,c.program,true).detach();
                        case "REVERSED"->construct(bank,c.reverse,false).detach();
                        case "CONSTITUENT"->bank[c.program[0]];
                        default->null;
                    };
                    boolean valid=true;
                    for(double[] x:c.arguments){
                        Tape.reset();
                        double[] prediction=x;
                        if(code==null)for(int a:c.program)prediction=apply(bank[a],prediction).v;
                        else prediction=apply(code,prediction).v;
                        double err=squared(prediction,HnaFunctionPilot.exact(source.world(),x,c.program));
                        total+=err;
                        if(Math.sqrt(err)<=.075)correct++;else valid=false;
                    }
                    if(valid)all++;
                }
                int construction=arm.equals("SEQUENTIAL")||arm.equals("CONSTITUENT")?0:length-1;
                System.out.printf(Locale.ROOT,"%d,%s,%s,256,%d,64,%d,%.9f,%d,%d%n",world,name,arm,correct,all,
                        Math.sqrt(total/256),construction,arm.equals("SEQUENTIAL")?length:1);
            }
        }
        Tape.reset();
    }

    private static void test(){
        Mat a=Mat.of(new double[][]{{1,2,0},{0,1,0},{0,0,1}});
        Mat b=Mat.of(new double[][]{{1,0,0},{0,2,0},{0,0,1}});
        double[] x={2,3,1};
        if(!Arrays.equals(apply(then(a,b),x).v,apply(b,apply(a,x).v).v)
                || Arrays.equals(apply(then(a,b),x).v,apply(then(b,a),x).v))
            throw new AssertionError("Order or composition contract incorrect");
        var p=new Param("op",3,3);
        System.arraycopy(a.v,0,p.v,0,a.v.length);
        Tape.reset();
        Tape.backward(Ops.mse(apply(then(p,b),x),Mat.row(0,0,0)));
        double expected=p.g[1], old=p.v[1], h=1e-5;
        p.v[1]=old+h; double plus=squared(apply(then(p,b),x).v,new double[3]);
        p.v[1]=old-h; double minus=squared(apply(then(p,b),x).v,new double[3]);p.v[1]=old;
        if(Math.abs((plus-minus)/(2*h)-expected)>1e-7||Math.abs(expected)<1e-8)throw new AssertionError("Gradient");
        System.out.println("OPERATOR: composition direction, order sensitivity and analytic/finite gradients passed");
    }

    public static void main(String[] args)throws Exception{
        if(args.length==1&&args[0].equals("test")){test();return;}
        if(args.length!=4)throw new IllegalArgumentException("world seed output classpath-signature");
        long world=Long.parseLong(args[0]),seed=Long.parseLong(args[1]);
        var data=HnaFunctionPilot.instrument(world);
        var net=new HnaOperatorPilot(seed);
        Path output=Path.of(args[2]);Files.createDirectories(output);
        String signature="OPERATOR/"+args[0]+"/"+args[1]+"/"+args[3];
        int start=0;
        for(int step:new int[]{900,450}){
            Path p=output.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,signature,net.model.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int t=start;t<UPDATES;t++){
            net.update(data.world(),seed,t);
            if((t+1)%450==0)HnaReinjectState.save(output.resolve("state-"+(t+1)+".bin"),signature,net.model.params);
        }
        net.evaluate(world,data);
    }
}
