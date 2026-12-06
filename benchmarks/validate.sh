#!/bin/zsh
# Validate the working tree against the original implementation and against a baseline commit:
#   1. identity: fingerprint of the whole final search graph on 32 experiments (original, baseline and working tree, both bit vector modes);
#   2. memory of the search graph on the heaviest experiments (baseline vs working tree, 'none' mode);
#   3. runtime: best of 3 on mid-sized runs, then interleaved full runs of careval and nursery (baseline vs working tree).
# Usage: benchmarks/validate.sh TAG [BASELINE_REF]   (results in $OUT/TAG_*.jsonl, summarised by benchmarks/summarize.py TAG)
setopt ERR_EXIT
TAG=$1; BASE_REF=${2:-HEAD}
ORIGINAL_REF=a700002    # Original implementation (main after the move to uv, before the memory work).
R=${0:A:h:h}; B=$R/benchmarks
OUT=${BENCH_OUT:-$R/benchmarks/output}; mkdir -p $OUT
extract() { local d=$OUT/sources/$1; rm -rf $d; mkdir -p $d; for f in $(git -C $R ls-tree --name-only $1 src/ | grep '\.py$'); do git -C $R show $1:$f > $d/${f:t}; done; echo $d; }
ORIG=$(extract $ORIGINAL_REF); BASE=$(extract $(git -C $R rev-parse --short $BASE_REF))
cd $B
SPECS=(monk1-o monk1 monk1-l monk1-f monk2-o monk2 monk2-f monk3-o monk3 monk3-f tictactoe-o tictactoe-f careval-o careval-f nursery-o nursery-f mushroom-o zoo-o zoo zoo-f lymph-o balance-o balance-f tictactoe:30000 careval:30000 nursery:5000 mushroom:1000 mushroom-f:1000 krvskp:2000 lymph:5000 lymph-f:5000 balance:30000)
uv run --project $R python identity.py --no_children --src $ORIG $SPECS > $OUT/${TAG}_id_orig.jsonl
uv run --project $R python identity.py --no_children --src $R/src --mode none $SPECS > $OUT/${TAG}_id_none.jsonl
uv run --project $R python identity.py --no_children --src $R/src --mode packed $SPECS > $OUT/${TAG}_id_packed.jsonl
uv run --project $R python identity.py --no_children --src $BASE --mode none $SPECS > $OUT/${TAG}_id_base.jsonl
: > $OUT/${TAG}_mem.jsonl
for spec in careval nursery tictactoe:150000 balance-f mushroom:15000 krvskp:20000 lymph:30000; do
  uv run --project $R python memory.py --src $BASE --mode none $spec | sed 's/"mode": "none"/"mode": "baseline"/' >> $OUT/${TAG}_mem.jsonl
  uv run --project $R python memory.py --src $R/src --mode none $spec | sed 's/"mode": "none"/"mode": "new"/' >> $OUT/${TAG}_mem.jsonl
done
MID=(monk2 careval-f tictactoe-f balance-f:150000 mushroom:2000 krvskp:4000)
uv run --project $R python runtime.py --k 3 --src $BASE --mode none $MID > $OUT/${TAG}_rt_head.jsonl
uv run --project $R python runtime.py --k 3 --src $R/src --mode none $MID > $OUT/${TAG}_rt_new.jsonl
: > $OUT/${TAG}_rti.jsonl
for round in 1 2; do for v in head new; do
  if [ $v = head ]; then SRC=$BASE; else SRC=$R/src; fi
  for d in careval nursery; do
    uv run --project $R python runtime_teardown.py --src $SRC $d | sed "s/^{/{\"version\": \"$v\", /" >> $OUT/${TAG}_rti.jsonl
  done
done; done
echo "validation $TAG done (baseline $BASE_REF)"
