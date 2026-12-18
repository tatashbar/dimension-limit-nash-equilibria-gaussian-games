#!/usr/bin/env bash
# Reruns the test programs of code/ and compares their outputs with code/outputs/. Comparisons ignore CR line ends.
# Usage: bash replay.sh [all|quick|<folder>]
set -uo pipefail
cd -- "$(dirname -- "$0")"
unset PYTHONOPTIMIZE
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mode=${1:-all}
if [[ -f MANIFEST.sha256 ]]; then
  sha256sum --quiet -c MANIFEST.sha256 && echo 'PASS SHA-256 manifest' || { echo 'FAIL SHA-256 manifest'; exit 1; }
fi
o=$(mktemp -d); o=$(cd "$o" && pwd); echo "New outputs in $o"
slow='copies/bridge_identity\.py|copies/cost_identity\.py|jumps/kernel_lemma\.py|orbits/angle_checks\.py|orbits/derivative\.py|orbits/ibp_identities\.py|orbits/rate\.py|persistence/power_derivatives\.py|reduction/toy_recursion\.py'
fail=0
for p in $(cd code && ls */*.py | sort); do
  case "$mode" in all) ;; quick) [[ $p =~ ^($slow)$ ]] && continue ;; *) [[ $p == $mode/* ]] || continue ;; esac
  mkdir -p "$o/$(dirname "$p")"
  if ! (cd "code/$(dirname "$p")" && python3 -I -B "$(basename "$p")") > "$o/${p%.py}.txt"; then
    echo "FAIL $p (exit status)"; fail=1; continue; fi
  if [[ "$(tr -d '\r' < "$o/${p%.py}.txt" | tail -1)" != 'RESULT: PASS' ]]; then echo "FAIL $p"; fail=1; continue; fi
  if cmp -s <(tr -d '\r' < "$o/${p%.py}.txt") <(tr -d '\r' < "code/outputs/${p%.py}.txt"); then echo "PASS $p (identical)"
  else echo "PASS $p (exit 0 and RESULT: PASS; printed values differ from code/outputs/${p%.py}.txt, see $o)"; fi
done
[[ $fail == 0 ]] && echo 'RESULT: PASS' || echo 'RESULT: FAIL'
exit $fail
