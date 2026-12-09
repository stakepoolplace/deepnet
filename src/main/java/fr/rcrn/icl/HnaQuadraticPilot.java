package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;
import java.nio.file.*;

public final class HnaQuadraticPilot {
    private static final int ACTIONS=6,UPDATES=900;
    final ParamStore params=new ParamStore();
    final Param coefficients;

    HnaQuadraticPilot(long seed){coefficients=params.add(Param.normal("quadratic",ACTIONS*10,3,.1,new Random(seed)));}

    private Mat predict(int action,double[] x){
        Mat basis=Mat.row(1,x[0],x[1],x[2],x[0]*x[0],x[1]*x[1],x[2]*x[2],x[0]*x[1],x[0]*x[2],x[1]*x[2]);
        return Ops.matmul(basis,Ops.sliceRows(coefficients,10*action,10*(action+1)));
    }
    private HnaOperatorProgression.Operation store(int action){
        Mat code=Ops.sliceRows(coefficients,10*action,10*(action+1)).detach();
        return x -> {
            Mat basis=Mat.row(1,x[0],x[1],x[2],x[0]*x[0],x[1]*x[1],x[2]*x[2],x[0]*x[1],x[0]*x[2],x[1]*x[2]);
            return Ops.matmul(basis,code).v;
        };
    }

    private record World(int[] source,int[] target,double[] strength){
        double[] next(int a,double[] x){
            double[] y=x.clone();y[target[a]]+=strength[a]*x[source[a]]*x[source[a]];return y;
        }
    }

    private static World world(long seed){
        Random random=new Random(seed);
        var pairs=new ArrayList<int[]>();
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)if(i!=j)pairs.add(new int[]{i,j});
        Collections.shuffle(pairs,random);
        int[] source=new int[6],target=new int[6];double[] strength=new double[6];
        for(int i=0;i<6;i++){
            source[i]=pairs.get(i)[0];target[i]=pairs.get(i)[1];
            strength[i]=(random.nextBoolean()?1:-1)*random.nextDouble(.25,.55);
        }
        return new World(source,target,strength);
    }

    private void update(World w,long seed,int step){
        Random random=new Random(seed*1631+step*7019L);
        params.zeroGrad();
        for(int i=0;i<8;i++){
            Tape.reset();
            int a=random.nextInt(ACTIONS);
            double[] x=random.doubles(3,-.55,.55).toArray();
            Tape.backward(Ops.mse(predict(a,x),Mat.row(w.next(a,x))));
        }
        params.scaleGrad(1.0/8);
        params.adamStep(.015);
        Tape.reset();
    }

    private static double rms(double[] x,double[] y){
        double d=0;for(int j=0;j<x.length;j++)d+=Math.pow(x[j]-y[j],2);return Math.sqrt(d/x.length);
    }

    private void evaluate(World w){
        var bank=new HnaOperatorProgression.Operation[ACTIONS];
        for(int a=0;a<ACTIONS;a++)bank[a]=store(a);
        System.out.println("length,domain,n,correct,rmse");
        for(int length:new int[]{1,2,4,8})for(boolean held:new boolean[]{false,true}){
            Random random=new Random(78113+length);
            double err=0;int hits=0;
            for(int i=0;i<256;i++){
                Tape.reset();
                int[] a=random.ints(length,0,ACTIONS).toArray();
                double[] x=random.doubles(3,-.55,.55).toArray();
                if(held)x[0]=(random.nextBoolean()?1:-1)*random.nextDouble(.65,.8);
                var operation=bank[a[0]];
                for(int j=1;j<length;j++)operation=operation.then(bank[a[j]]);
                double[] y=x;
                for(int j:a)y=w.next(j,y);
                double d=rms(operation.apply(x),y);
                if(d<=.075)hits++;
                err+=d*d;
            }
            System.out.printf(Locale.ROOT,"%d,%s,256,%d,%.9f%n",length,held?"held_axis":"seen",hits,Math.sqrt(err/256));
        }
    }

    public static void main(String[] args)throws Exception{
        if(args.length!=4)throw new IllegalArgumentException("world seed output class-signature");
        long w=Long.parseLong(args[0]),seed=Long.parseLong(args[1]);
        var world=world(w);var model=new HnaQuadraticPilot(seed);
        Path output=Path.of(args[2]);Files.createDirectories(output);
        String id="O2/"+args[0]+"/"+args[1]+"/"+args[3];
        int start=0;
        for(int step:new int[]{900,450}){
            Path p=output.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,model.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int t=start;t<UPDATES;t++){
            model.update(world,seed,t);
            if((t+1)%450==0)HnaReinjectState.save(output.resolve("state-"+(t+1)+".bin"),id,model.params);
        }
        model.evaluate(world);
    }
}
