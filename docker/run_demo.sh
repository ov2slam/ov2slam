#!/bin/bash
# Headless OV²SLAM demo on EuRoC MAV sequences (ASL format under $DATA/EuRoC/<SEQ>, see
# docker/fetch_euroc.sh). For each sequence: convert to a rosbag once ($DATA/bags/<SEQ>.bag), start
# roscore + ov2slam_node with the upstream EuRoC parameter file, play the bag (real time by default,
# 20 Hz as in the paper), wait for the node's own end-of-sequence detection (it writes its trajectory
# files and shuts down), then compute the ATE RMSE against the ground truth with eval_ate.py.
# Args: sequence names (default V1_01_easy).
# Env: DATA=/data, OUT=$DATA/out, MODE=stereo|mono, PRESET=accurate|average|fast, RATE=1.0,
#      ATE_MAX=0.3 (pass threshold in m on the final trajectory), TIMEOUT=900 (s per sequence)

source /opt/ros/noetic/setup.bash
source /catkin_ws/devel/setup.bash
DATA=${DATA:-/data}; OUT=${OUT:-$DATA/out}; MODE=${MODE:-stereo}; PRESET=${PRESET:-accurate}
RATE=${RATE:-1.0}; ATE_MAX=${ATE_MAX:-0.3}; TIMEOUT=${TIMEOUT:-900}
SEQS=${*:-V1_01_easy}
PARAMS=/catkin_ws/src/ov2slam/parameters_files/$PRESET/euroc/euroc_$MODE.yaml
PORT=$((11311 + ${ROS_DOMAIN_ID:-0}))
export ROS_MASTER_URI=http://localhost:$PORT ROS_HOME=$OUT/ros
mkdir -p "$OUT" "$DATA/bags" "$ROS_HOME" || { echo "[demo] cannot write to $OUT (run with --user \$(id -u):\$(id -g))"; echo "[demo] RESULT: FAIL"; exit 1; }
echo "[demo] host: $(nproc) CPUs visible, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)"
echo "[demo] parameters: $PARAMS (mode $MODE, preset $PRESET), playback rate $RATE"

SUMMARY=(); FAIL=0
for S in $SEQS; do
  echo "================ [demo] $S ================"
  GT=$DATA/EuRoC/$S/mav0/state_groundtruth_estimate0/data.csv
  BAG=$DATA/bags/$S.bag
  RUN=$OUT/${S}_${MODE}_${PRESET}
  if [ ! -s "$GT" ]; then echo "[demo] $S: missing $GT (run docker/fetch_euroc.sh)"; FAIL=1; continue; fi
  if [ ! -s "$BAG" ]; then python3 /opt/demo/asl_to_bag.py "$DATA/EuRoC/$S" "$BAG" || { FAIL=1; continue; }; fi
  rm -rf "$RUN"; mkdir -p "$RUN"; cd "$RUN" || exit 1
  roscore -p "$PORT" > roscore.log 2>&1 &
  RC=$!; sleep 4
  rosrun ov2slam ov2slam_node "$PARAMS" > ov2slam.log 2>&1 &
  NODE=$!; sleep 3
  T0=$(date +%s)
  rosbag play -q -r "$RATE" "$BAG" > rosbag.log 2>&1
  echo "[demo] $S: bag played in $(( $(date +%s) - T0 )) s; waiting for ov2slam_node to finish"
  W=0
  while kill -0 $NODE 2>/dev/null && [ $W -lt "$TIMEOUT" ]; do sleep 2; W=$((W + 2)); done
  if kill -0 $NODE 2>/dev/null; then echo "[demo] $S: node still running after ${TIMEOUT} s, stopping it"; kill -INT $NODE; sleep 5; kill -9 $NODE 2>/dev/null; fi
  wait $NODE; RCODE=$?
  echo "[demo] $S: ov2slam_node exit code $RCODE"
  # 134 = upstream main() returns with joinable std::threads (std::terminate) after the results were written
  kill -INT $RC 2>/dev/null; wait $RC 2>/dev/null
  echo "[demo] $S: loops closed (pose graph + loose BA): $(grep -c 'PoseGraph\] >>> Closing a loop' ov2slam.log)"
  grep -E "Trajectory|written|fullPoseGraph" ov2slam.log | sed "s/^/[demo] $S: /" | head -n 8
  ls -l ov2slam_*.txt 2>/dev/null | awk '{print "[demo] " $9 ": " $5 " bytes"}'
  if [ ! -s ov2slam_traj.txt ]; then echo "[demo] $S: no trajectory written"; tail -n 20 ov2slam.log; FAIL=1; continue; fi
  R=$(python3 /opt/demo/eval_ate.py "$GT" "$RUN" "$PARAMS" "$S" "$MODE")
  echo "$R" | grep -v '^SUMMARY'
  L=$(echo "$R" | grep '^SUMMARY'); SUMMARY+=("$L")
  IFS='|' read -r _ _ _ _ _ final cov <<< "$L"
  python3 -c "import sys; sys.exit(0 if float('$final') < $ATE_MAX and float('$cov') >= 80 else 1)" || FAIL=1
done

echo "================ [demo] summary ($MODE, $PRESET) ================"
printf '%-16s %7s %9s %16s %16s %8s\n' seq frames gt_len_m ATE_online_m ATE_final_m cover%
for L in "${SUMMARY[@]}"; do
  IFS='|' read -r _ n f gl on fin cov <<< "$L"
  printf '%-16s %7s %9s %16s %16s %8s\n' "$n" "$f" "$gl" "$on" "$fin" "$cov"
done
if [ ${#SUMMARY[@]} -gt 0 ] && [ $FAIL -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
