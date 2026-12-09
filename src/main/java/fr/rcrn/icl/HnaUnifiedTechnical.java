package fr.rcrn.icl;

import fr.rcrn.neural.ad.*;
import java.util.*;

public final class HnaUnifiedTechnical {
    enum Task { FUNCTION, FACTORS, CONDITIONAL, ACTION, ASSOC, CTX }
    record Example(Mat slots,Mat context,Mat target) {}

    private static Example example(Task task,int id){
        int a=id&1,b=(id>>1)&1,c=(id>>2)&1,d=(id>>3)&1,ctx=(id>>4)&1;
        double[][] state={{a,b,0},{c,d,0}};
        double[][] next={state[0].clone(),state[1].clone()};
        switch(task){
            case FUNCTION -> {next[0][0]=b;next[0][1]=a^ctx;}
            case FACTORS -> next[0][0]=a^ctx;
            case CONDITIONAL -> next[0][1]=b^(a&ctx);
            case ACTION -> {if(a==ctx)next[0][1]=1-b;next[0][2]=a==ctx?1:0;}
            case ASSOC -> {
                // Slots present the keys 0,1 in sampled order. Which key is requested is observable.
                state[0][0]=a;state[1][0]=1-a;
                next[0][0]=a;next[1][0]=1-a;
                next[0][2]=a==ctx?b:d;
            }
            case CTX -> next[0][0]=ctx==0?a:c;
        }
        return new Example(Mat.of(state),Mat.row(ctx,1-ctx,0),Mat.of(next));
    }

    private static void checks(){
        var m=new HnaUnifiedCell(83,3);
        var e=example(Task.CONDITIONAL,23);
        if(!Arrays.equals(e.slots.v,HnaUnifiedCell.combine(e.slots,new Mat(2,3),e.target).v))
            throw new AssertionError("Zero gate should preserve state");
        Mat ctx=Mat.row(1,0,0),other=Mat.row(0,1,0);
        Tape.reset();
        var first=m.bind(ctx,HnaUnifiedCell.Gate.SOFT);
        var second=m.bind(other,HnaUnifiedCell.Gate.SOFT);
        Mat product=first.then(second).apply(e.slots);
        Tape.reset();
        if(!Arrays.equals(product.v,second.apply(first.apply(e.slots)).v))throw new AssertionError("Composition");
        Tape.reset();
        Mat g=m.step(e.slots,ctx,HnaUnifiedCell.Gate.COMPETITIVE).gate();
        for(int i=0;i<g.c;i++)if(Math.abs(g.get(0,i)+g.get(1,i)-1)>1e-14)
            throw new AssertionError("Gate budget");
        Tape.reset();
        Tape.backward(Ops.mse(m.step(e.slots,ctx,HnaUnifiedCell.Gate.SOFT).next(),e.target));
        double expected=m.gateHead.b.g[0],x=m.gateHead.b.v[0],h=1e-5;
        Tape.reset();m.gateHead.b.v[0]=x+h;double plus=Ops.mse(m.step(e.slots,ctx,HnaUnifiedCell.Gate.SOFT).next(),e.target).scalar();
        Tape.reset();m.gateHead.b.v[0]=x-h;double minus=Ops.mse(m.step(e.slots,ctx,HnaUnifiedCell.Gate.SOFT).next(),e.target).scalar();
        m.gateHead.b.v[0]=x;
        if(Math.abs(expected)<1e-7||Math.abs((plus-minus)/(2*h)-expected)>1e-7)throw new AssertionError("Gate derivative");
        System.err.println("UNIFIED: preserve-by-zero, shared composition, gate budget and finite-difference gradient passed");
    }

    private static void fit(Task task,double penalty,HnaUnifiedCell.Gate gate){
        var m=new HnaUnifiedCell(83,3);
        Random r=new Random(94031);
        for(int step=0;step<320;step++){
            m.model.params.zeroGrad();
            for(int j=0;j<4;j++){
                Tape.reset();
                var ex=example(task,r.nextInt(32));
                var out=m.step(ex.slots,ex.context,gate);
                Tape.backward(Ops.add(Ops.mse(out.next(),ex.target),Ops.scale(Ops.meanAll(out.gate()),penalty)));
            }
            m.model.params.scaleGrad(.25);
            m.model.params.clipGlobalNorm(1);
            m.model.params.adamStep(.002);
            if(!m.model.params.allFinite())throw new ArithmeticException("Nonfinite parameters");
        }
        int exact=0;double gateSum=0;
        for(int i=0;i<32;i++){
            Tape.reset();
            var e=example(task,i);
            var pred=m.step(e.slots,e.context,gate);
            boolean right=true;
            for(int j=0;j<e.target.v.length;j++)if((pred.next().v[j]>.5)!=(e.target.v[j]>.5))right=false;
            if(right)exact++;
            gateSum+=Arrays.stream(pred.gate().v).average().orElseThrow();
        }
        System.out.printf(Locale.ROOT,"%s,%s,%.3f,32,%d,%.8f%n",task,gate,penalty,exact,gateSum/32);
    }

    public static void main(String[] args){
        checks();
        if(args.length!=0)return;
        System.out.println("task,mode,penalty,n,exact,mean_gate");
        for(Task task:Task.values())fit(task,0,HnaUnifiedCell.Gate.SOFT);
        for(Task task:List.of(Task.FACTORS,Task.CONDITIONAL)){
            fit(task,0,HnaUnifiedCell.Gate.RESIDUAL);
            fit(task,.03,HnaUnifiedCell.Gate.SOFT);
            fit(task,0,HnaUnifiedCell.Gate.COMPETITIVE);
        }
    }
}
