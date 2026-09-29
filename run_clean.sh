#!/usr/bin/env bash
#  full clean benchmark, from scratch, single sequential pass.

#  Every data produced here is a wall clock measurement, so the whole
#  run is one process: NS+COS, then CAT, then MRC-fast, then W-Z
#  with nothing else permitted on the machine.


#  KNOWN_MAX skips W-Z above a size already known to exceed the cap
#  for example: W-Z solved m=65,536 in 1055 s and failed at m=131,072).
#  Setting KNOWN_MAX=0 probe every family and measure its reach instead.
#
set -u

R=results
mkdir -p "$R"
CAP="${CAP:-1200}"
KNOWN_MAX="${KNOWN_MAX:-65536}"
A=instances_all
G="${GRID_DIR:-../Instances/goto}"   # grid*.min live here

INST=""
for f in "$A"/*.min; do [ -f "$f" ] && INST="$INST $f"; done
for g in grid64x64 grid128x128 grid256x256 grid512x512; do
  [ -f "$G/$g.min" ] && INST="$INST $G/$g.min"
done

arcs() { grep -m1 '^p min' "$1" 2>/dev/null | awk '{print $4}'; }

family() {
  b=$(basename "$1" .min)
  case "$b" in
    grid[0-9]*)   echo grid ;;
    netgen8_*)    echo netgen8 ;;
    netgen_sr_*)  echo netgen_sr ;;
    netgen_lo8_*) echo netgen_lo8 ;;
    netgen_deg_*) echo netgen_deg ;;
    netgen_sp_*)  echo netgen_sp ;;
    transport_*)  echo transport ;;
    *)            echo other ;;
  esac
}

manifest() {
  for f in $INST; do
    m=$(arcs "$f"); [ -z "$m" ] && continue
    printf "%s\t%s\t%s\n" "$(family "$f")" "$m" "$f"
  done | sort -k1,1 -k2,2n
}

probe() {
  solver="$1"; out="$2"; usemax="$3"
  rm -f "$out"
  first=1; closed=""
  while IFS=$'\t' read -r fam m f; do
    skip=0
    for pair in $closed; do
      cf=${pair%%:*}; cm=${pair##*:}
      if [ "$cf" = "$fam" ] && [ "$m" -ge "$cm" ]; then skip=1; break; fi
    done
    if [ $skip -eq 1 ]; then
      echo "  $(basename "$f")  m=$m  SKIPPED (family $fam closed)"; continue
    fi
    if [ "$usemax" -gt 0 ] && [ "$m" -gt "$usemax" ]; then
      echo "  $(basename "$f")  m=$m  SKIPPED (above KNOWN_MAX)"; continue
    fi
    if [ $first -eq 1 ]; then
      timeout "$CAP" ./benchmark.exe "$out" "$f" --solvers "$solver" 2>&1 \
        | grep -E "$solver:|n="
      rc=${PIPESTATUS[0]}; first=0
    else
      timeout "$CAP" ./benchmark.exe "$out" "$f" --solvers "$solver" --append 2>&1 \
        | grep -E "$solver:|n="
      rc=${PIPESTATUS[0]}
    fi
    if [ "$rc" -eq 124 ]; then
      echo "  $(basename "$f")  m=$m  TIMEOUT (${CAP}s) -- closing $fam at m>=$m"
      closed="$closed $fam:$m"
    fi
  done < <(manifest)
}

echo "=== clean benchmark, $(echo $INST | wc -w) instances, started $(date) ==="

echo
echo "=== [1/2] MRC-fast  $(date +%H:%M:%S) ==="
probe mrcfast "$R/clean_mrcf.csv" 0

echo
echo "=== [2/2] W-Z  $(date +%H:%M:%S) ==="
probe wz "$R/clean_wz.csv" "$KNOWN_MAX"

echo
echo "=== ALL DONE $(date) ==="
