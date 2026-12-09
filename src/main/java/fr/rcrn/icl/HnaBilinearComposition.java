package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.nio.file.*;
import java.util.*;

public final class HnaBilinearComposition {
    static final int UPDATES=900,BATCH=6;
    final ParamStore params=new ParamStore();
    private final Param[] channel=new Param[3];

    HnaBilinearComposition(long seed){
        Random r=new Random(seed);
        for(int k=0;k<channel.length;k++)
            channel[k]=params.add(Param.normal("bilinear.channel."+k,3,3,.05,r));
    }

    Mat then(Mat first,Mat second){
        Mat sum=new Mat(3,3);
        for(int k=0;k<3;k++){
            Mat outer=Ops.matmul(Ops.sliceCols(second,k,k+1),Ops.sliceRows(first,k,k+1));
            sum=Ops.add(sum,Ops.mul(channel[k],outer));
        }
        return sum;
    }

    private static double[] sample(Random r,boolean outer){
        double[] x;double d;
        do{x=r.doubles(3,-1,1).toArray();d=Math.sqrt(HnaContinuousWorld.squared(x));}while(d==0||d>1);
        double radius=outer?r.nextDouble(.85,1):r.nextDouble(.15,.70);
        for(int j=0;j<3;j++)x[j]*=radius/d;
        return x;
    }

    private void update(Mat[] bank,HnaContinuousWorld world,long seed,int step){
        Random random=new Random(seed*81389+step*19531L);
        params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            int a=random.nextInt(6),b=random.nextInt(6);
            double[] x=sample(random,false);
            Tape.reset();
            var prediction=HnaOperatorPilot.apply(then(bank[a],bank[b]),x);
            var expected=Mat.row(world.step(world.step(x,a),b));
            Tape.backward(Ops.mse(prediction,expected));
        }
        params.scaleGrad(1.0/BATCH);
        params.clipGlobalNorm(1);
        params.adamStep(.015);
        if(!params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static double mse(double[] actual,double[] expected){
        double error=0;
        for(int j=0;j<3;j++){double d=actual[j]-expected[j];error+=d*d;}
        return error/3;
    }

    private interface Compose {Mat then(Mat a,Mat b);}

    private static void evaluate(String arm,HnaFunctionPilot.Instrument data,Mat[] bank,Compose f){
        for(String panel:List.of("held_left","held_right","held_radius","balanced_four")){
            Random random=new Random(64021+(panel.equals("balanced_four")?1:0));
            int correct=0,all=0;
            double error=0;
            List<HnaFunctionPilot.Program> programs=panel.equals("balanced_four")?data.deep():data.held();
            for(int i=0;i<64;i++){
                Tape.reset();
                int[] a=programs.get(random.nextInt(programs.size())).actions();
                Mat code=switch(panel){
                    case "held_right"->f.then(bank[a[0]],f.then(bank[a[1]],bank[a[2]]));
                    case "balanced_four"->f.then(f.then(bank[a[0]],bank[a[1]]),f.then(bank[a[2]],bank[a[3]]));
                    default->f.then(f.then(bank[a[0]],bank[a[1]]),bank[a[2]]);
                };
                code=code.detach();
                boolean every=true;
                for(int j=0;j<4;j++){
                    Tape.reset();
                    double[] x=sample(random,panel.equals("held_radius"));
                    double mse=mse(HnaOperatorPilot.apply(code,x).v,HnaFunctionPilot.exact(data.world(),x,a));
                    error+=mse;
                    if(Math.sqrt(mse)<=.075)correct++;else every=false;
                }
                if(every)all++;
            }
            System.out.printf(Locale.ROOT,"%s,%s,256,%d,64,%d,%.9f%n",arm,panel,correct,all,Math.sqrt(error/256));
        }
        Tape.reset();
    }

    private static void test(){
        Mat a=Mat.of(new double[][]{{1,2,0},{0,1,1},{0,0,1}}),b=Mat.of(new double[][]{{1,0,0},{0,2,0},{1,0,1}});
        var m=new HnaBilinearComposition(1);
        for(Param p:m.channel)Arrays.fill(p.v,1);
        if(!Arrays.equals(HnaOperatorPilot.then(a,b).v,m.then(a,b).v))throw new AssertionError("Bilinear contraction");
        Tape.reset();
        Tape.backward(Ops.mse(m.then(a,b),new Mat(3,3)));
        int i=4;Param p=m.channel[1];
        double d=p.g[i],h=1e-5;
        p.v[i]=1+h;double plus=Ops.mse(m.then(a,b),new Mat(3,3)).scalar();
        p.v[i]=1-h;double minus=Ops.mse(m.then(a,b),new Mat(3,3)).scalar();
        if(Math.abs((plus-minus)/(2*h)-d)>1e-7||Math.abs(d)<1e-8)throw new AssertionError("Gradient");
        System.out.println("BILINEAR: product compatibility and finite-difference gradient passed");
    }

    public static void main(String[] args)throws Exception{
        if(args.length==1&&args[0].equals("test")){test();return;}
        if(args.length!=6)throw new IllegalArgumentException("world seed base base-digest output signature");
        long world=Long.parseLong(args[0]),seed=Long.parseLong(args[1]);
        var data=HnaFunctionPilot.instrument(world);
        var source=new HnaOperatorPilot(seed);
        if(HnaReinjectState.load(Path.of(args[2]),"OPERATOR/"+args[0]+"/"+args[1]+"/"+args[3],source.model.params)!=900)
            throw new IllegalStateException("Expected trained primitive bank");
        Mat[] bank=new Mat[6];
        for(int a=0;a<6;a++){Tape.reset();bank[a]=source.primitive(a).detach();}
        var learned=new HnaBilinearComposition(seed);
        Path output=Path.of(args[4]);Files.createDirectories(output);
        String id="BILINEAR/"+world+"/"+seed+"/"+args[3]+"/"+args[5];
        int start=0;
        for(int t:new int[]{900,450}){
            Path p=output.resolve("state-"+t+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,learned.params)!=t)throw new IllegalStateException();start=t;break;}
        }
        for(int t=start;t<UPDATES;t++){
            learned.update(bank,data.world(),seed,t);
            if((t+1)%450==0)HnaReinjectState.save(output.resolve("state-"+(t+1)+".bin"),id,learned.params);
        }
        var random=new HnaBilinearComposition(seed);
        System.out.println("arm,panel,n,correct,codes,all_four,rmse");
        evaluate("FIXED",data,bank,HnaOperatorPilot::then);
        evaluate("RANDOM",data,bank,random::then);
        evaluate("LEARNED",data,bank,learned::then);
        double deviation=0;
        for(Param p:learned.channel)for(double v:p.v)deviation=Math.max(deviation,Math.abs(1-v));
        System.err.printf(Locale.ROOT,"max_coefficient_deviation_from_fixed=%.9f%n",deviation);
    }
}
