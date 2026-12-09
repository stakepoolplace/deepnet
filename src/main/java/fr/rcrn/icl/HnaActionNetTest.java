package fr.rcrn.icl;

import fr.rcrn.neural.ad.Tape;
import java.util.Arrays;
import java.util.List;
import java.util.Random;

public final class HnaActionNetTest {
    public static void main(String[] args) {
        var world = new ActWorld(36101, false);
        var scene = world.scene(new Random(5), false);
        int tool = 0;
        while (!world.tool[scene.kind[tool]]) tool++;
        var take = new ActWorld.GA(ActWorld.GRASP, tool, -1);
        var release = new ActWorld.GA(ActWorld.RELEASE, tool, -1);
        var episode = HnaActionRollout.episode(world, scene, ActWorld.blank(), List.of(take, release));
        var counterfactual = HnaActionRollout.episode(world, scene, ActWorld.blank(), List.of(take, take));
        var net = new HnaActionNet(19);
        for (var bridge : HnaActionNet.Bridge.values()) {
            var a = net.predict(episode.observations(), bridge);
            var b = net.predict(counterfactual.observations(), bridge);
            if (!Arrays.equals(a.getFirst().state(), b.getFirst().state())
                    || a.getFirst().feasible() != b.getFirst().feasible())
                throw new AssertionError("Future action affected prediction");
            var teacher = HnaActionRollout.oracleInput(episode, net::oneStep, -1);
            if (!Arrays.equals(a.getFirst().state(), teacher.getFirst().state()))
                throw new AssertionError("First state must match without an intervention");
            net.model.params.zeroGrad();
            Tape.reset();
            var loss = net.loss(episode, bridge);
            Tape.backward(loss);
            if (!(net.model.params.gradNorm() > 0) || !net.model.params.allFinite())
                throw new AssertionError("No valid training signal through " + bridge);
        }
        System.out.println("HNA ActionNet: forward/backward, supplied-action causality and oracle-site identity passed");
    }
}
