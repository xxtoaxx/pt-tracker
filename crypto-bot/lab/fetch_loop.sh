#!/bin/bash
# 回数上限に達したら1時間待って続きから（キャッシュ済みは再取得しない）
cd "$(dirname "$0")/.."
for s in $(cat lab/sip_universe.txt); do
  while true; do
    out=$(python -m lab.intraday_data "$s" 2>&1 | tail -1)
    echo "$(date -u +%H:%M) $out"
    if echo "$out" | grep -q "回数上限"; then sleep 3700; else break; fi
  done
done
echo ALLDONE
