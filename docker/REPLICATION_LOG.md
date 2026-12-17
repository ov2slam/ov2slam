---
venue: RAL
year: 2021
repo: ov2slam__ov2slam
url: https://github.com/ov2slam/ov2slam
commit: 72228fb
paper: "OV$^{2}$SLAM: A Fully Online and Versatile Visual SLAM for Real-Time Applications"
languages: C++
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, docker/run_demo.sh, docker/asl_to_bag.py, docker/eval_ate.py, docker/fetch_euroc.sh, docker/remote_zip.py
base_image: ros:noetic-perception-focal
gpu_required: "no"
data: downloaded EuRoC V1_01_easy (ASL zip 1.15 GB; MH_04_difficult 0.73 GB optional)
demo: stereo OV2SLAM (paper's accurate EuRoC parameters, loop closing on) on EuRoC bags played in real time (20 Hz), node self-terminates and writes trajectories, ATE RMSE vs ground truth
run_command: docker build --progress=plain --build-arg JOBS=3 -t osrr/ov2slam__ov2slam:demo . && docker/fetch_euroc.sh <data> V1_01_easy && docker run --rm --name osrr_ov2slam --user $(id -u):$(id -g) -v <data>:/data osrr/ov2slam__ov2slam:demo
result: success
result_detail: "Stereo, real time, LC on: V1_01_easy ATE 0.041/0.043 m in 2 runs (paper 0.09), 7-10 loops closed; MH_04_difficult ATE 0.101 m per frame, 0.062 m keyframes (paper 0.06 w. LC / 0.12 no LC); [demo] RESULT: PASS"
fixes: Ubuntu libopencv-contrib-dev lacks xfeatures2d -> OpenCV 4.2.0 + contrib (minimal module list) built into /usr/local; build_thirdparty.sh steps re-run in Dockerfile with -j3; OpenGV pinned and built; EuRoC fetched from ETH Research Collection by range requests (old ETH server gone) and converted ASL->rosbag; exit code 134 at shutdown tolerated (upstream main() returns with joinable threads)
image_size: 4.62 GB
build_minutes: 12
work_minutes: 80
date: "2026-12-17"
---

## Summary

OV²SLAM (stereo/mono visual SLAM, KLT tracking, anchored-inverse-depth BA, online BoW loop closing)
builds under ROS Noetic / Ubuntu 20.04 and runs headless on EuRoC. With the paper's `accurate` stereo
parameters (loop closing on, `force_realtime: 1`) and real-time bag playback on 3 CPUs, it processes
the whole sequences, closes loops, writes its trajectory files and exits by itself. ATE RMSE (SE3
alignment, body frame): V1_01_easy 0.041 m and 0.043 m in two runs (paper Table II: 0.09 m),
MH_04_difficult 0.101 m per-frame and 0.062 m for the keyframe trajectory (paper: 0.06 m w. LC,
0.12 m no LC). Result: success.

## Repository

- ROS 1 catkin package (`ov2slam_node <params.yaml>`), images from `/cam0/image_raw`, `/cam1/image_raw`.
- Bundled Thirdparty: Ceres 2.0, Sophus, obindex2 + iBoW-LCD (shared libs), backward-cpp; built by `build_thirdparty.sh`.
- Optional OpenGV (paper results used it); OpenCV contrib (xfeatures2d BRIEF) required by default (`WITH_OPENCV_CONTRIB ON` hard-set in CMakeLists).
- Parameter presets `parameters_files/{accurate,average,fast}/{euroc,kitti,tartanair}`; `benchmark_scripts/euroc_bench.sh` (author's hard-coded paths).
- No Dockerfile, no tests, no bundled data. HEAD 72228fb (April 2024 README update).

## Steps

1. Read README / CMakeLists / node. The node ends itself when no image arrives for 100x the frame
   period, writes `ov2slam_traj.txt` (time + T_w_cam0), `ov2slam_kfs_traj.txt`, and with LC
   `ov2slam_full_traj_wlc(_opt).txt` (frame index instead of time), then calls `ros::requestShutdown()`.
2. Data: the original ETH EuRoC server is gone. Reused the range-request fetcher written for the
   msckf_vio replication (`docker/fetch_euroc.sh` + `remote_zip.py`, ETH Research Collection
   DOI 10.3929/ethz-b-000690084), checked it still lists the archive; for the local runs the already
   downloaded ASL directories were copied. `docker/asl_to_bag.py` converts ASL to a rosbag with the
   EuRoC topics (V1_01_easy: 5824 images).
3. Dockerfile on `ros:noetic-perception-focal`: apt Ceres deps, OpenGV (pinned 91f4b19, -march=native),
   then the `build_thirdparty.sh` steps written out with `JOBS` (=3) parallel jobs, `catkin_make --pkg ov2slam -j3`.
   All containers run with `--cpus=3`, `-e NVIDIA_VISIBLE_DEVICES=void`, `-e ROS_DOMAIN_ID=67`; builds with `JOBS=3`.
4. First build failed at the OV²SLAM step:
   `src/feature_extractor.cpp:36:10: fatal error: opencv2/xfeatures2d.hpp: No such file or directory`
   (Ubuntu's `libopencv-contrib-dev` 4.2 ships without xfeatures2d). Instead of switching to the ORB
   fallback (which would need editing CMakeLists), built OpenCV 4.2.0 (the version ROS Noetic uses) with
   opencv_contrib, `BUILD_LIST=core,imgproc,imgcodecs,highgui,features2d,flann,calib3d,video,xfeatures2d`,
   into /usr/local, and pointed obindex2/ibow_lcd/OV²SLAM at it (`-DOpenCV_DIR`). Build log:
   `OPENCV CONTRIB FOUND! BRIEF DESCRIPTOR WILL BE USED!`, `iBoW-LCD found!`, `Found Opengv lib`, `Found Ceres lib : 2.0.0`.
   Build ~12 min (OpenCV 5.5 min, Thirdparty 3 min, OV²SLAM 1 min); image 4.62 GB.
5. First run: `run_demo.sh` had `set -u`, which breaks `/opt/ros/noetic/setup.bash` (`ROS_MASTER_URI: unbound variable`); removed.
6. Second run (V1_01_easy): full sequence processed, 7 loops closed, all trajectory files written, then
   the node aborts on exit (`terminate called without an active exception`, exit 134): upstream `main()`
   returns with the SLAM and sync `std::thread`s still joinable. Happens after the results are written,
   so the demo only reports the exit code.
7. `docker/eval_ate.py`: moves T_w_cam0 to the body (IMU) frame with `body_T_cam0` from the parameter
   file, nearest-stamp association (< 10 ms), SE3 Umeyama alignment (Sim3 also printed); evaluates the
   per-frame online trajectory, the keyframe trajectory and the final pose-graph trajectory with LC.
   PASS if final ATE < 0.3 m (`ATE_MAX`) and >= 80% of the GT duration covered.
8. Third run with V1_01_easy and MH_04_difficult (below). The LC-optimized per-frame file differs from
   the online per-frame file by only ~2.5 mm, so both give the same ATE; the keyframe trajectory
   (refined by BA and the loop corrections) is the most accurate.

## Result

```
[demo] host: 16 CPUs visible, 11th Gen Intel(R) Core(TM) i7-11700KF @ 3.60GHz
[demo] parameters: /catkin_ws/src/ov2slam/parameters_files/accurate/euroc/euroc_stereo.yaml (mode stereo, preset accurate), playback rate 1.0
================ [demo] V1_01_easy ================
[demo] V1_01_easy: bag played in 147 s; waiting for ov2slam_node to finish
[demo] V1_01_easy: ov2slam_node exit code 134
[demo] V1_01_easy: loops closed (pose graph + loose BA): 10
[eval] V1_01_easy: GT 143.6 s, path 58.59 m; 2898 frames processed (145.6 s)
[eval] V1_01_easy online      :  2898 poses,  2859 matched (100% of GT time): ATE RMSE SE3 0.043 m (max 0.084), Sim3 0.037 m (scale 1.012)
[eval] V1_01_easy keyframes   :   517 poses,   514 matched (99% of GT time): ATE RMSE SE3 0.039 m (max 0.075), Sim3 0.035 m (scale 1.010)
[eval] V1_01_easy full_lc_opt :  2898 poses,  2859 matched (100% of GT time): ATE RMSE SE3 0.043 m (max 0.084), Sim3 0.037 m (scale 1.012)
================ [demo] MH_04_difficult ================
[asl_to_bag] /data/EuRoC/MH_04_difficult: 4065 images -> /data/bags/MH_04_difficult.bag
[demo] MH_04_difficult: bag played in 102 s; waiting for ov2slam_node to finish
[demo] MH_04_difficult: ov2slam_node exit code 134
[demo] MH_04_difficult: loops closed (pose graph + loose BA): 3
[eval] MH_04_difficult: GT 98.8 s, path 91.75 m; 2032 frames processed (101.5 s)
[eval] MH_04_difficult online      :  2032 poses,  1976 matched (100% of GT time): ATE RMSE SE3 0.101 m (max 0.210), Sim3 0.097 m (scale 1.005)
[eval] MH_04_difficult keyframes   :   410 poses,   407 matched (99% of GT time): ATE RMSE SE3 0.062 m (max 0.189), Sim3 0.061 m (scale 1.001)
[eval] MH_04_difficult full_lc_opt :  2032 poses,  1976 matched (100% of GT time): ATE RMSE SE3 0.101 m (max 0.210), Sim3 0.096 m (scale 1.005)
================ [demo] summary (stereo, accurate) ================
seq               frames  gt_len_m     ATE_online_m      ATE_final_m   cover%
V1_01_easy          2898     58.59            0.043            0.043      100
MH_04_difficult     2032     91.75            0.101            0.101      100
[demo] RESULT: PASS
```

First V1_01_easy run: 2912 frames (none dropped), 7 loops, ATE 0.041 m online / 0.037 m keyframes.

| Sequence | this run (per frame / keyframes) | paper Table II, stereo w. LC | paper, stereo no LC |
|---|---|---|---|
| V1_01_easy | 0.041-0.043 / 0.037-0.039 m | 0.09 m | 0.09 m |
| MH_04_difficult | 0.101 / 0.062 m | 0.06 m | 0.12 m |

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/ov2slam__ov2slam.git
cd ov2slam__ov2slam
docker build --progress=plain --build-arg JOBS=3 -t osrr/ov2slam__ov2slam:demo .
docker/fetch_euroc.sh <data> V1_01_easy            # optional: MH_04_difficult
docker run --rm --name osrr_ov2slam --cpus=3 --user $(id -u):$(id -g) -v <data>:/data osrr/ov2slam__ov2slam:demo
# more sequences / other modes:
docker run --rm --name osrr_ov2slam --user $(id -u):$(id -g) -v <data>:/data -e MODE=mono -e PRESET=fast \
  osrr/ov2slam__ov2slam:demo V1_01_easy MH_04_difficult
```

Outputs (bags, trajectories, node logs) go to `<data>/bags` and `<data>/out/<seq>_<mode>_<preset>/`.

## Limitations / notes

- Only stereo `accurate` was run, on 2 of the 11 EuRoC sequences, single runs (plus one repeat of V1_01_easy);
  KITTI (registration required) and TartanAir were not run. Mono, `fast` and the high-rate experiments (Table III) not run.
- The paper does not state the exact ATE protocol (frame, which trajectory file); here body-frame,
  SE3-aligned, per-frame and keyframe trajectories are reported. V1_01_easy is better than the paper's
  0.09 m; MH_04 per-frame matches the paper's no-LC value and keyframes match the w. LC value.
- Real-time mode (`force_realtime: 1`) drops frames when the CPU is busy (2898 of 2912 in run 2), so results vary slightly between runs.
- CMakeLists hard-codes `-march=native` (Ceres and OpenGV are built with it too): the image is tuned to the build host's CPU and may crash elsewhere; rebuild on the target machine.
- The node exits with code 134 (std::terminate on joinable threads in `main()`) after writing results; harmless but would be fixed by joining the threads.
- Image runs as non-root user `slam` (uid 1000); pass `--user $(id -u):$(id -g)` so the mounted data directory is writable.
- No GPU used or needed.

## Reviewer note (2026-12-17)

Checked in the source and logs:
- In the paper's Table II, OV2SLAM stereo gets 0.09 m with loop closing and 0.09 m without on V1 01, and 0.06 m with and 0.12 m without on MH 04. These are medians over 5 real-time runs, and the agent's comparison quotes them correctly.
- run2.log shows SE3 ATE of 0.043 m (online), 0.039 m (keyframes) and 0.043 m (final) on V1_01_easy, and 0.101, 0.062 and 0.101 m on MH_04_difficult, then `[demo] RESULT: PASS`.
- src/feature_extractor.cpp:36 includes opencv2/xfeatures2d.hpp and uses BriefDescriptorExtractor, so the OpenCV contrib build is needed.
- CMakeLists.txt:32 sets `-O3 -Wall -march=native -g`.
- No ov2slam container is left running, and only untracked files were added to the repo.

The result stays success: the paper's main stereo VSLAM numbers were compared on 2 of the 10 sequences it evaluates and match or beat them. Caveats: only those 2 sequences, 1–2 runs instead of the median of 5, and no KITTI, TartanAir, mono or Table III experiments.
