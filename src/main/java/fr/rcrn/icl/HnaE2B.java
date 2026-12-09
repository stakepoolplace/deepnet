package fr.rcrn.icl;

import fr.rcrn.neural.Mlp;
import fr.rcrn.neural.ad.*;
import java.util.*;
import java.nio.file.*;

public final class HnaE2B {
    enum Arm { N3, SELECTIVE }
    private static final int WIDTH=4,BATCH=8,UPDATES=1200;
    private static final int[] QUERIES={22,23,24,25};
    record Trial(int input,int first,int middle,int second,int end) {}
    private record Step(Mat logits) {}
    private final Arm arm;
    final ParamStore params;
    private final Hna model;
    private final Mlp select;
    private final Param routes;

    private HnaE2B(Arm arm,long seed){
        this.arm=arm;
        if(arm==Arm.N3){
            model=new Hna(HnaReinject.N3,seed);params=model.params;select=null;routes=null;
        }else{
            model=null;params=new ParamStore();
            Random r=new Random(seed);
            select=new Mlp(params,"shared",13,48,2,r);
            routes=params.add(Param.normal("out.route",32,4,.1,r));
        }
    }

    private static Mat factors(int x){
        Mat m=new Mat(4,2);
        for(int j=0;j<4;j++)m.set(j,(x>>j)&1,1);
        return m;
    }
    private static Mat one(int n,int j){
        Mat m=new Mat(1,n);m.v[j]=1;return m;
    }

    private Step step(Mat state,int action){
        if(arm==Arm.SELECTIVE){
            Mat value=Ops.sliceCols(state,1,2);
            var results=new ArrayList<Mat>(4);
            for(int j=0;j<4;j++){
                Mat weights=Ops.softmaxRows(Ops.sliceRows(routes,4*action+j,4*action+j+1));
                results.add(select.forward(Ops.concatCols(List.of(Ops.matmul(weights,value),one(8,action),one(4,j)))));
            }
            return new Step(Ops.concatRows(results));
        }
        Mat codes=Ops.sliceRows(model.tokens.E,HcmtWorld.TOK_STATE,HcmtWorld.TOK_STATE+2);
        Mat input=Ops.concatRows(List.of(Ops.matmul(state,codes),model.tokens.lookup(action),model.tokens.lookup(QUERIES)));
        Mat scores=model.forwardUnits(input,null).logits();
        return new Step(Ops.sliceCols(Ops.sliceRows(scores,input.r-WIDTH,input.r),0,2));
    }

    private static int[] bits(int y){
        int[] values=new int[WIDTH];for(int i=0;i<WIDTH;i++)values[i]=(y>>i)&1;return values;
    }

    private void update(List<Trial> data,long stream,int step){
        Random r=new Random(stream*7211+step*8177);
        params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            Trial t=data.get(r.nextInt(data.size()));
            Tape.reset();
            Step first=step(factors(t.input),t.first);
            Step second=step(Ops.softmaxRows(first.logits),t.second);
            Tape.backward(Ops.scale(Ops.add(Ops.crossEntropyRows(first.logits,bits(t.middle)),
                    Ops.crossEntropyRows(second.logits,bits(t.end))),.5));
        }
        params.scaleGrad(1.0/BATCH);
        params.clipGlobalNorm(1);
        params.adamStep(.001*Math.min(1,(step+1)/100.0));
        if(!params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static int decode(Mat logits){
        int x=0;
        for(int i=0;i<WIDTH;i++)if(logits.get(i,1)>logits.get(i,0))x|=1<<i;
        return x;
    }

    private void evaluate(Path input)throws Exception{
        int[][] n=new int[2][2],correct=new int[2][2],bits=new int[2][2],oracle=new int[2][2],ref=new int[8][16];
        for(String line:Files.readAllLines(input.resolve("reference.tsv"))){
            int[] p=Arrays.stream(line.split(" ")).mapToInt(Integer::parseInt).toArray();
            ref[p[0]][p[1]]=p[2];
        }
        for(String line:Files.readAllLines(input.resolve("eval.tsv"))){
            int[] p=Arrays.stream(line.split(" ")).mapToInt(Integer::parseInt).toArray();
            Tape.reset();
            int prediction=decode(step(factors(p[1]),p[0]).logits);
            int i=p[3],j=p[4];
            n[i][j]++;
            if(prediction==p[2])correct[i][j]++;
            if(ref[p[0]][p[1]]==p[2])oracle[i][j]++;
            bits[i][j]+=WIDTH-Integer.bitCount(prediction^p[2]);
        }
        System.out.println("panel,input_hold,output_hold,n,correct,bits,n_bits");
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)
            System.out.printf("one,%d,%d,%d,%d,%d,%d%n",i,j,n[i][j],correct[i][j],bits[i][j],n[i][j]*WIDTH);
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)if(oracle[i][j]!=n[i][j])
            throw new IllegalStateException("Support oracle mismatch");
        Tape.reset();
    }

    public static void main(String[] args)throws Exception{
        if(args.length!=5)throw new IllegalArgumentException("arm id input output classpath-signature");
        var arm=Arm.valueOf(args[0]);
        long id=Long.parseLong(args[1]);
        var net=new HnaE2B(arm,id+17);
        Path input=Path.of(args[2]),output=Path.of(args[3]);Files.createDirectories(output);
        List<Trial> train=new ArrayList<>();
        for(String s:Files.readAllLines(input.resolve("train.tsv"))){
            int[] p=Arrays.stream(s.split(" ")).mapToInt(Integer::parseInt).toArray();
            train.add(new Trial(p[0],p[1],p[2],p[3],p[4]));
        }
        String signature="E2B/"+args[0]+"/"+args[1]+"/"+input.getFileName()+"/"+args[4];
        int start=0;
        for(int step:new int[]{1200,600}){
            Path p=output.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,signature,net.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int t=start;t<UPDATES;t++){
            net.update(train,id*351L+17,t);
            if((t+1)%600==0)HnaReinjectState.save(output.resolve("state-"+(t+1)+".bin"),signature,net.params);
        }
        net.evaluate(input);
    }
}
