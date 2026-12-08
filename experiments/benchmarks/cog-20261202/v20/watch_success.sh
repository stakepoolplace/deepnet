#!/bin/sh
# Arrêt opérationnel sur succès (critère préenregistré COMP3 §4 : perte de fenêtre <= 0,10 et exactitude >= 0,97 à un jalon).
while true; do
  for f in comp3/*.log; do
    [ -f "$f" ] || continue; grep -q "TRAIN_DONE\|ARRET_SUR_SUCCES\|STOP_REGLE" "$f" && continue
    l=$(grep LADDER "$f" | tail -1); [ -z "$l" ] && continue
    ls=$(echo "$l" | sed 's/.*loss_fenetre=\([0-9.]*\).*/\1/'); ac=$(echo "$l" | sed 's/.*acc=\([0-9.]*\).*/\1/')
    if [ "$(echo "$ls <= 0.10 && $ac >= 0.97" | bc -l)" = 1 ]; then
      p=$(head -1 "$f"); task=$(echo "$p" | sed 's/.*task=\([^ ]*\).*/\1/'); arch=$(echo "$p" | sed 's/.*arch=\([^ ]*\).*/\1/'); seed=$(echo "$p" | sed 's/.*seed=\([^ ]*\).*/\1/')
      n=$(basename "$f" .log); lr=$(echo "$n" | sed 's/.*_lr\([0-9.]*\)_c.*/\1/'); cu=$(echo "$n" | sed 's/.*_c\([0-9.]*\)$/\1/'); b=$(echo "$n" | sed 's/.*_b\([0-9]*\)_lr.*/\1/')
      echo "ARRET_SUR_SUCCES $l" >> "$f"; pkill -f "[R]elComp3 $task $arch $seed 400000 $b $lr $cu"
    fi
  done; sleep 20
done
