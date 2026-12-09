package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.nio.file.*;
import java.util.*;

public final class HnaLearnedRoutes {
    private static final int ACTIONS=8, UPDATES=1200, BATCH=8;
    enum Family { LITERALS, CLAUSES, CLAUSES_PRIOR }
    record Trial(int input,int first,int middle,int second,int end) {}
    record Evaluation(int[][] truth,boolean[] held) {}
    final ParamStore params=new ParamStore();
    final Param routes;
    private final Mat[] observe;
    private final int width;
    private final Mat complexity;

    HnaLearnedRoutes(int width,Family family,long seed){
        this.width=width;
        int[] candidates=dictionary(width,family);
        routes=params.add(Param.normal("out.route",ACTIONS*width,candidates.length,.05,new Random(seed)));
        if(family==Family.CLAUSES_PRIOR){
            var simple=new HashSet<Integer>();
            for(int literal:dictionary(width,Family.LITERALS))simple.add(literal);
            complexity=new Mat(candidates.length,1);
            for(int j=0;j<candidates.length;j++){
                if(simple.contains(candidates[j])){
                    for(int i=0;i<routes.r;i++)routes.v[i*routes.c+j]+=Math.log(5);
                }else complexity.v[j]=1;
            }
        }else complexity=null;
        observe=new Mat[1<<width];
        for(int x=0;x<observe.length;x++){
            observe[x]=new Mat(candidates.length,2);
            for(int j=0;j<candidates.length;j++)observe[x].set(j,bit(candidates[j],x),1);
        }
    }

    private static int bit(int x,int j){return (x>>j)&1;}

    private static int[] dictionary(int width,Family family){
        var result=new TreeSet<Integer>();
        int states=1<<width, mask=(1<<states)-1;
        int[] literals=new int[width];
        for(int j=0;j<width;j++){
            for(int x=0;x<states;x++)literals[j]|=bit(x,j)<<x;
            result.add(literals[j]);result.add(literals[j]^mask);
        }
        if(family!=Family.LITERALS){
            result.add(0);result.add(mask);
            for(int p=0;p<width;p++)for(int s1:new int[]{0,mask}){
                int first=literals[p]^s1;
                addRule(result,literals,mask,first,p,-1);
                for(int q=p+1;q<width;q++)for(int s2:new int[]{0,mask})
                    addRule(result,literals,mask,first&(literals[q]^s2),p,q);
            }
        }
        return result.stream().mapToInt(Integer::intValue).toArray();
    }

    private static void addRule(Set<Integer> out,int[] inputs,int mask,int condition,int p,int q){
        out.add(condition);
        for(int j=0;j<inputs.length;j++)if(j!=p&&j!=q){
            out.add(inputs[j]^condition);out.add(inputs[j]^condition^mask);
        }
    }

    Mat probabilities(int x,int a){
        return Ops.matmul(Ops.softmaxRows(Ops.sliceRows(routes,a*width,(a+1)*width)),observe[x]);
    }

    private Mat loss(int x,int a,int y){
        Mat p=probabilities(x,a);
        Mat sum=new Mat(1,1);
        for(int j=0;j<width;j++)sum=Ops.add(sum,Ops.nll(Ops.sliceRows(p,j,j+1),bit(y,j)));
        if(complexity!=null){
            Mat distribution=Ops.softmaxRows(Ops.sliceRows(routes,a*width,(a+1)*width));
            sum=Ops.add(sum,Ops.scale(Ops.sumAll(Ops.matmul(distribution,complexity)),.02));
        }
        return Ops.scale(sum,1.0/width);
    }

    private int predict(int x,int a){
        Tape.reset();
        Mat p=probabilities(x,a);
        int y=0;
        for(int j=0;j<width;j++)if(p.get(j,1)>.5)y|=1<<j;
        return y;
    }

    private void update(List<Trial> data,long stream,int step){
        Random r=new Random(stream*7211+step*8177);
        params.zeroGrad();
        for(int i=0;i<BATCH;i++){
            Trial t=data.get(r.nextInt(data.size()));
            Tape.reset();
            Tape.backward(Ops.scale(Ops.add(loss(t.input,t.first,t.middle),loss(t.middle,t.second,t.end)),.5));
        }
        params.scaleGrad(1.0/BATCH);
        params.clipGlobalNorm(1);
        params.adamStep(.015);
        if(!params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        Tape.reset();
    }

    private static Evaluation readEval(Path file,int width)throws Exception{
        int states=1<<width;
        var truth=new int[ACTIONS][states];
        var held=new boolean[states];
        for(String line:Files.readAllLines(file)){
            int[] p=Arrays.stream(line.split(" ")).mapToInt(Integer::parseInt).toArray();
            truth[p[0]][p[1]]=p[2];
            held[p[1]]=p[3]!=0;
        }
        return new Evaluation(truth,held);
    }

    private void evaluate(Evaluation e){
        int[][] n=new int[2][2],correct=new int[2][2],bits=new int[2][2];
        int states=1<<width;
        int[][] predicted=new int[ACTIONS][states];
        for(int x=0;x<states;x++)for(int a=0;a<ACTIONS;a++){
            int y=e.truth[a][x], guess=predict(x,a);
            predicted[a][x]=guess;
            int i=e.held[x]?1:0,j=e.held[y]?1:0;
            n[i][j]++;
            if(y==guess)correct[i][j]++;
            bits[i][j]+=width-Integer.bitCount(y^guess);
        }
        System.out.println("panel,input_hold,output_hold,n,correct,bits,n_bits");
        for(int i=0;i<2;i++)for(int j=0;j<2;j++)
            System.out.printf("one,%d,%d,%d,%d,%d,%d%n",i,j,n[i][j],correct[i][j],bits[i][j],width*n[i][j]);
        for(int length:new int[]{2,20})for(int held=0;held<2;held++){
            int good=0;
            Random r=new Random(85921+length+held);
            for(int i=0;i<64;i++){
                int x;
                do x=r.nextInt(states);while(e.held[x]!=(held!=0));
                int y=x,p=x;
                boolean valid=true;
                for(int j=0;j<length;j++){
                    int a=r.nextInt(ACTIONS);
                    y=e.truth[a][y];p=predicted[a][p];valid&=y==p;
                }
                if(valid)good++;
            }
            System.out.printf("trajectory%d,%d,-1,64,%d,0,0%n",length,held,good);
        }
        Tape.reset();
    }

    private static void test(){
        if(dictionary(4,Family.LITERALS).length!=8||dictionary(4,Family.CLAUSES).length<=8)throw new AssertionError();
        var net=new HnaLearnedRoutes(3,Family.LITERALS,17);
        Tape.reset();
        Tape.backward(net.loss(2,1,7));
        int index=net.routes.c*3;
        double expected=net.routes.g[index], old=net.routes.v[index], h=1e-5;
        Tape.reset();net.routes.v[index]=old+h;double plus=net.loss(2,1,7).scalar();
        Tape.reset();net.routes.v[index]=old-h;double minus=net.loss(2,1,7).scalar();net.routes.v[index]=old;
        if(Math.abs((plus-minus)/(2*h)-expected)>1e-7||Math.abs(expected)<1e-8)throw new AssertionError("Route gradient");
        System.out.println("ROUTES: dictionary coverage and analytic/finite gradient comparison passed");
    }

    public static void main(String[] args)throws Exception{
        if(args.length==1&&args[0].equals("test")){test();return;}
        if(args.length!=6)throw new IllegalArgumentException("width world family input output signature");
        int width=Integer.parseInt(args[0]), w=Integer.parseInt(args[1]);
        var family=Family.valueOf(args[2]);
        Path input=Path.of(args[3]),output=Path.of(args[4]);
        Files.createDirectories(output);
        long stream=width==3?(34101L+w)*351+17+w:w*351L+17;
        var net=new HnaLearnedRoutes(width,family,17L+w);
        List<Trial> data=new ArrayList<>();
        if(width==3){
            for(var t:HnaFactorReferences.support(new HnaFactorPilot.World(34101+w),w,"STRICT"))
                data.add(new Trial(t.x(),t.a(),t.y(),t.b(),t.z()));
        }else for(String line:Files.readAllLines(input.resolve("train.tsv"))){
            int[] p=Arrays.stream(line.split(" ")).mapToInt(Integer::parseInt).toArray();
            data.add(new Trial(p[0],p[1],p[2],p[3],p[4]));
        }
        String id="ROUTES/"+args[0]+"/"+args[1]+"/"+args[2]+"/"+input.getFileName()+"/"+args[5];
        int start=0;
        for(int step:new int[]{1200,600}){
            Path p=output.resolve("state-"+step+".bin");
            if(Files.exists(p)){if(HnaReinjectState.load(p,id,net.params)!=step)throw new IllegalStateException();start=step;break;}
        }
        for(int step=start;step<UPDATES;step++){
            net.update(data,stream,step);
            if((step+1)%600==0)HnaReinjectState.save(output.resolve("state-"+(step+1)+".bin"),id,net.params);
        }
        if(width==4)net.evaluate(readEval(input.resolve("eval.tsv"),width));
        else{
            var world=new HnaFactorPilot.World(34101+w);
            int[][] truth=new int[ACTIONS][8];boolean[] held=new boolean[8];
            for(int x=0;x<8;x++){
                held[x]=HnaFactorReferences.held(w,x);
                for(int a=0;a<ACTIONS;a++)truth[a][x]=world.apply(x,a);
            }
            net.evaluate(new Evaluation(truth,held));
        }
    }
}
