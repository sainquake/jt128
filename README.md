# JT128 Tools

Simple Python utilities for working with a Hesai JT128 lidar over UDP.

## What this repo can do

1. Capture raw JT128 UDP packets to a `.pcap` file.
2. Show a live 3D point cloud from JT128 packets.
3. Read and print IMU values from JT128 packet tails in real time.

## Files

- `capture_jt128_frame.py`  
  Captures a short window of point-cloud UDP packets and saves them as PCAP.

- `jt128_live_viewer.py`  
  Decodes JT128 point-cloud UDP payloads and renders a live 3D cloud (`matplotlib`).

- `jt128_imu_live.py`  
  Parses IMU fields from JT128 packet tail and prints live values in console.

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

## Notes

- If UTC time looks like `1970-...`, lidar time sync (GNSS/PTP) is likely not locked yet.
- For best geometry accuracy, production pipelines should use the per-device angle correction file from Hesai.
