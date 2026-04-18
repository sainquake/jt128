# JT128 Tools

Simple Python utilities for working with a Hesai JT128 lidar over UDP.

## What this repo can do

1. Capture raw JT128 UDP packets to a `.pcap` file.
2. Show a live 3D point cloud from JT128 packets.
3. Read and print IMU values from JT128 packet tails in real time.
4. Build a simple accumulated map with IMU-based AHRS orientation compensation.
5. Run AHRS-only state estimation in console (angles + local coordinates).
6. Visualize AHRS in 3D (body axes + displacement trajectory).
7. Run lidar-only odometry from frame-to-frame point cloud alignment (ICP).

## Files

- `capture_jt128_frame.py`  
  Captures a short window of point-cloud UDP packets and saves them as PCAP.

- `jt128_live_viewer.py`  
  Decodes JT128 point-cloud UDP payloads and renders a live 3D cloud (`matplotlib`).

- `jt128_imu_live.py`  
  Parses IMU fields from JT128 packet tail and prints live values in console.

- `jt128_live_mapper.py`  
  Accumulates frames into a top-view map, compensating orientation using IMU AHRS (Mahony, quaternion).

- `jt128_ahrs_live.py`  
  Computes AHRS state online and prints Euler angles and local XYZ/VXYZ state in console.

- `jt128_ahrs_3d_view.py`  
  Shows AHRS orientation as 3D body-axis triad and plots position trajectory in real time.

- `jt128_lidar_odometry_3d_view.py`  
  Computes lidar odometry from consecutive point clouds (ICP) and visualizes odometry axes + trajectory.

## Device/network assumptions

- Lidar IP: `192.168.1.201`
- Host IP in same subnet, for example: `192.168.1.1/24`
- JT128 point-cloud UDP destination port: `2368`

## Requirements

- Python 3.10+
- Packages:
  - `numpy`
  - `matplotlib`

Install:

```bash
python -m pip install numpy matplotlib
```

## Usage

### 1) Capture a short frame/window to PCAP

```bash
python .\capture_jt128_frame.py
```

Useful options:

```bash
python .\capture_jt128_frame.py --packets 200 --out .\frame_200pkts.pcap
python .\capture_jt128_frame.py --duration 0.2 --out .\frame_0p2s.pcap
```

### 2) Live point cloud viewer

```bash
python .\jt128_live_viewer.py
```

Example with custom limits:

```bash
python .\jt128_live_viewer.py --ip 192.168.1.201 --port 2368 --min-dist 0.5 --max-dist 80 --max-points 50000 --point-size 1.0
```

### 3) Live IMU in console

```bash
python .\jt128_imu_live.py
```

With custom output rate:

```bash
python .\jt128_imu_live.py --rate 10
```

Output includes:
- UDP sequence
- UTC timestamp from packet fields
- IMU temperature
- motor RPM
- acceleration `(g)` for X/Y/Z
- angular velocity `(dps)` for X/Y/Z

### 4) Live map builder (IMU AHRS compensated)

```bash
python .\jt128_live_mapper.py
```

Example:

```bash
python .\jt128_live_mapper.py --ip 192.168.1.201 --port 2368 --voxel 0.08 --max-dist 80
```

Notes for mapper:
- This script compensates full orientation (roll/pitch/yaw) from IMU using a 6-axis AHRS.
- Without magnetometer/GNSS heading, yaw still drifts over long runs.
- It assumes no translation (no GPS/odometry), so this is still a simple orientation-compensated map.

### 5) AHRS state in console (angles + local coordinates)

```bash
python .\jt128_ahrs_live.py
```

Example:

```bash
python .\jt128_ahrs_live.py --rate 20 --gyro-calib-seconds 3 --kp 1.2 --ki 0.05
```

Recommended calibration flow:

```bash
python .\jt128_ahrs_live.py --gyro-calib-seconds 15 --accel-6pos --accel-hold-seconds 3 --save-calib
python .\jt128_ahrs_live.py --load-calib --dt-source sensor --zupt-mode hard --rate 20
```

Outputs:
- roll/pitch/yaw in degrees
- local position `x/y/z` in meters
- local velocity `vx/vy/vz` in m/s
- local linear acceleration in m/s^2

### 6) AHRS 3D viewer (axes + trajectory)

Without calibration:

```bash
python .\jt128_ahrs_3d_view.py --calib-source none
```

Use calibration from file:

```bash
python .\jt128_ahrs_3d_view.py --calib-source file --calib-file .\jt128_imu_calib.json
```

### 7) Lidar odometry 3D viewer (ICP)

```bash
python .\jt128_lidar_odometry_3d_view.py
```

Example (lighter + more robust defaults):

```bash
python .\jt128_lidar_odometry_3d_view.py --min-dist 0.8 --max-dist 30 --voxel 0.3 --icp-points 800 --icp-iters 8 --corr-dist 0.8 --plot-rate 10 --render-every 2 --fixed-view
```

Fast presets:

```bash
python .\jt128_lidar_odometry_3d_view.py --profile light --fixed-view
python .\jt128_lidar_odometry_3d_view.py --profile ultra --fixed-view
```

Console-only mode (no 3D window):

```bash
python .\jt128_lidar_odometry_3d_view.py --profile ultra --no-gui --console-rate 5
```

## Notes

- If UTC time looks like `1970-...`, lidar time sync (GNSS/PTP) is likely not locked yet.
- For best geometry accuracy, production pipelines should use the per-device angle correction file from Hesai.
