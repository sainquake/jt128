#!/usr/bin/env python3
import argparse
import json
import math
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from jt128_imu_live import parse_imu_from_payload


G0 = 9.80665


def quat_multiply(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    w0, x0, y0, z0 = q
    w1, x1, y1, z1 = r
    return np.array(
        [
            w0 * w1 - x0 * x1 - y0 * y1 - z0 * z1,
            w0 * x1 + x0 * w1 + y0 * z1 - z0 * y1,
            w0 * y1 - x0 * z1 + y0 * w1 + z0 * x1,
            w0 * z1 + x0 * y1 - y0 * x1 + z0 * w1,
        ],
        dtype=np.float64,
    )


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_to_euler_deg(q: np.ndarray) -> Tuple[float, float, float]:
    w, x, y, z = q

    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)

    return math.degrees(roll), math.degrees(pitch), math.degrees(yaw)


class MahonyAHRS:
    def __init__(self, kp: float = 1.2, ki: float = 0.05):
        self.kp = kp
        self.ki = ki
        self.q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # world <- body
        self.integral = np.zeros(3, dtype=np.float64)

    def update(self, gyro_dps: np.ndarray, accel_g: np.ndarray, dt: float):
        if dt <= 0.0 or dt > 0.5:
            return

        gyro_rad = np.deg2rad(gyro_dps.astype(np.float64, copy=False))
        a = accel_g.astype(np.float64, copy=False)
        a_norm = float(np.linalg.norm(a))
        if a_norm < 1e-9:
            return
        a /= a_norm

        q0, q1, q2, q3 = self.q
        vx = 2.0 * (q1 * q3 - q0 * q2)
        vy = 2.0 * (q0 * q1 + q2 * q3)
        vz = q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3
        err = np.array(
            [
                a[1] * vz - a[2] * vy,
                a[2] * vx - a[0] * vz,
                a[0] * vy - a[1] * vx,
            ],
            dtype=np.float64,
        )

        self.integral += err * (self.ki * dt)
        gyro_corr = gyro_rad + self.kp * err + self.integral
        q_dot = 0.5 * quat_multiply(self.q, np.array([0.0, *gyro_corr], dtype=np.float64))
        self.q = quat_normalize(self.q + q_dot * dt)


@dataclass
class Calibration:
    gyro_bias_dps: np.ndarray
    acc_bias_g: np.ndarray
    acc_scale: np.ndarray


@dataclass
class NavState:
    pos_m: np.ndarray
    vel_mps: np.ndarray
    lin_acc_world_mps2: np.ndarray


class SensorClock:
    def __init__(self):
        self.last_sod = None
        self.day_offset = 0.0

    def update(self, sod_seconds: float) -> Optional[float]:
        if sod_seconds is None:
            return None
        if self.last_sod is not None and sod_seconds < self.last_sod - 43200.0:
            self.day_offset += 86400.0
        self.last_sod = sod_seconds
        return sod_seconds + self.day_offset


def default_calibration() -> Calibration:
    return Calibration(
        gyro_bias_dps=np.zeros(3, dtype=np.float64),
        acc_bias_g=np.zeros(3, dtype=np.float64),
        acc_scale=np.ones(3, dtype=np.float64),
    )


def load_calibration(path: Path) -> Calibration:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    return Calibration(
        gyro_bias_dps=np.asarray(obj.get("gyro_bias_dps", [0.0, 0.0, 0.0]), dtype=np.float64),
        acc_bias_g=np.asarray(obj.get("acc_bias_g", [0.0, 0.0, 0.0]), dtype=np.float64),
        acc_scale=np.asarray(obj.get("acc_scale", [1.0, 1.0, 1.0]), dtype=np.float64),
    )


def save_calibration(path: Path, calib: Calibration):
    obj = {
        "gyro_bias_dps": calib.gyro_bias_dps.tolist(),
        "acc_bias_g": calib.acc_bias_g.tolist(),
        "acc_scale": calib.acc_scale.tolist(),
    }
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def read_imu_sample(sock: socket.socket, ip: str, deadline_s: Optional[float] = None):
    while True:
        if deadline_s is not None and time.time() > deadline_s:
            raise TimeoutError("Timed out waiting for IMU packet from lidar.")
        try:
            payload, (src_ip, _src_port) = sock.recvfrom(65535)
        except TimeoutError:
            continue
        if src_ip != ip:
            continue
        imu = parse_imu_from_payload(payload)
        if imu is None:
            continue
        return imu


def estimate_gyro_bias(sock: socket.socket, ip: str, seconds: float) -> np.ndarray:
    samples: List[np.ndarray] = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        imu = read_imu_sample(sock, ip, deadline_s=t0 + seconds + 5.0)
        samples.append(np.asarray(imu["gyro_dps"], dtype=np.float64))
    if not samples:
        return np.zeros(3, dtype=np.float64)
    return np.mean(np.vstack(samples), axis=0)


def collect_static_accel_mean(sock: socket.socket, ip: str, seconds: float) -> np.ndarray:
    acc_samples: List[np.ndarray] = []
    t0 = time.time()
    deadline = t0 + seconds + 8.0
    while time.time() - t0 < seconds:
        imu = read_imu_sample(sock, ip, deadline_s=deadline)
        acc_samples.append(np.asarray(imu["accel_g"], dtype=np.float64))
    if not acc_samples:
        return np.zeros(3, dtype=np.float64)
    return np.mean(np.vstack(acc_samples), axis=0)


def six_position_accel_calibration(sock: socket.socket, ip: str, hold_seconds: float):
    poses = ["+X up", "-X up", "+Y up", "-Y up", "+Z up", "-Z up"]
    means = []
    print("")
    print("6-position accel calibration:")
    print("Keep sensor static in each pose, then press Enter.")
    for pose in poses:
        input(f"Pose {pose}. Press Enter to sample {hold_seconds:.1f}s...")
        m = collect_static_accel_mean(sock, ip, hold_seconds)
        means.append(m)
        print(f"  mean accel[g] = ({m[0]:+.4f}, {m[1]:+.4f}, {m[2]:+.4f})")

    arr = np.vstack(means)
    max_v = np.max(arr, axis=0)
    min_v = np.min(arr, axis=0)
    bias = 0.5 * (max_v + min_v)
    denom = max_v - min_v
    scale = np.ones(3, dtype=np.float64)
    valid = np.abs(denom) > 1e-6
    scale[valid] = 2.0 / denom[valid]
    return bias, scale


def corrected_imu(imu: dict, calib: Calibration, user_gyro_bias: np.ndarray, user_acc_bias: np.ndarray):
    gyro = np.asarray(imu["gyro_dps"], dtype=np.float64)
    acc = np.asarray(imu["accel_g"], dtype=np.float64)
    gyro_corr = gyro - calib.gyro_bias_dps - user_gyro_bias
    acc_corr = (acc - calib.acc_bias_g - user_acc_bias) * calib.acc_scale
    return gyro_corr, acc_corr


def update_navigation(
    state: NavState,
    q_world_from_body: np.ndarray,
    accel_body_g: np.ndarray,
    gyro_dps: np.ndarray,
    dt: float,
    zupt_mode: str,
    zupt_acc_thresh: float,
    zupt_gyro_thresh_dps: float,
):
    if dt <= 0.0 or dt > 0.5:
        return

    r_wb = quat_to_rotmat(q_world_from_body)
    r_bw = r_wb.T
    a_body = accel_body_g * G0
    g_world = np.array([0.0, 0.0, G0], dtype=np.float64)
    g_body = r_bw @ g_world
    lin_a_body = a_body - g_body
    lin_a_world = r_wb @ lin_a_body

    acc_norm = float(np.linalg.norm(lin_a_world))
    gyro_norm = float(np.linalg.norm(gyro_dps))
    is_static = acc_norm < zupt_acc_thresh and gyro_norm < zupt_gyro_thresh_dps

    if zupt_mode == "hard":
        if is_static:
            state.vel_mps[:] = 0.0
            lin_a_world[:] = 0.0
        else:
            if acc_norm < 2.5 * zupt_acc_thresh:
                lin_a_world *= 0.25
            state.vel_mps *= 0.995
    else:
        if is_static:
            state.vel_mps[:] = 0.0

    state.lin_acc_world_mps2 = lin_a_world
    state.vel_mps += lin_a_world * dt

    speed = float(np.linalg.norm(state.vel_mps))
    if speed > 5.0:
        state.vel_mps *= 5.0 / speed

    state.pos_m += state.vel_mps * dt


def main():
    parser = argparse.ArgumentParser(
        description="Live JT128 AHRS state (Euler + local XYZ) from IMU fields in point-cloud packets."
    )
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="JT128 point-cloud UDP port")
    parser.add_argument("--rate", type=float, default=20.0, help="Console output rate in lines/sec")
    parser.add_argument("--kp", type=float, default=1.2, help="Mahony AHRS proportional gain")
    parser.add_argument("--ki", type=float, default=0.05, help="Mahony AHRS integral gain")
    parser.add_argument("--dt-source", choices=["sensor", "host"], default="sensor")
    parser.add_argument("--gyro-x-bias", type=float, default=0.0, help="Extra gyro X bias (dps)")
    parser.add_argument("--gyro-y-bias", type=float, default=0.0, help="Extra gyro Y bias (dps)")
    parser.add_argument("--gyro-z-bias", type=float, default=0.0, help="Extra gyro Z bias (dps)")
    parser.add_argument("--acc-x-bias", type=float, default=0.0, help="Extra accel X bias (g)")
    parser.add_argument("--acc-y-bias", type=float, default=0.0, help="Extra accel Y bias (g)")
    parser.add_argument("--acc-z-bias", type=float, default=0.0, help="Extra accel Z bias (g)")
    parser.add_argument("--calib-file", default="jt128_imu_calib.json", help="Calibration JSON path")
    parser.add_argument("--load-calib", action="store_true", help="Load calibration from --calib-file")
    parser.add_argument("--save-calib", action="store_true", help="Save calibration to --calib-file")
    parser.add_argument("--gyro-calib-seconds", type=float, default=0.0, help="Static gyro calibration seconds")
    parser.add_argument("--accel-6pos", action="store_true", help="Run interactive 6-position accel calibration")
    parser.add_argument("--accel-hold-seconds", type=float, default=2.5, help="Hold time for each 6-pos sample")
    parser.add_argument("--zupt-mode", choices=["normal", "hard"], default="hard")
    parser.add_argument("--zupt-acc-thresh", type=float, default=0.25, help="ZUPT accel threshold (m/s^2)")
    parser.add_argument("--zupt-gyro-thresh", type=float, default=0.8, help="ZUPT gyro threshold (dps)")
    args = parser.parse_args()

    calib_path = Path(args.calib_file)
    calib = default_calibration()
    if args.load_calib and calib_path.exists():
        calib = load_calibration(calib_path)
        print(f"Loaded calibration from {calib_path.resolve()}")

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(1.0)

    if args.gyro_calib_seconds > 0.0:
        print(f"Collecting gyro bias for {args.gyro_calib_seconds:.1f}s (keep sensor still)...")
        calib.gyro_bias_dps = estimate_gyro_bias(sock, args.ip, args.gyro_calib_seconds)
        print(
            f"Gyro bias[dps]=({calib.gyro_bias_dps[0]:+.5f},"
            f"{calib.gyro_bias_dps[1]:+.5f},{calib.gyro_bias_dps[2]:+.5f})"
        )

    if args.accel_6pos:
        acc_bias, acc_scale = six_position_accel_calibration(sock, args.ip, args.accel_hold_seconds)
        calib.acc_bias_g = acc_bias
        calib.acc_scale = acc_scale
        print(
            f"Accel bias[g]=({acc_bias[0]:+.5f},{acc_bias[1]:+.5f},{acc_bias[2]:+.5f}) "
            f"scale=({acc_scale[0]:+.5f},{acc_scale[1]:+.5f},{acc_scale[2]:+.5f})"
        )

    if args.save_calib:
        save_calibration(calib_path, calib)
        print(f"Saved calibration to {calib_path.resolve()}")

    ahrs = MahonyAHRS(kp=args.kp, ki=args.ki)
    nav = NavState(
        pos_m=np.zeros(3, dtype=np.float64),
        vel_mps=np.zeros(3, dtype=np.float64),
        lin_acc_world_mps2=np.zeros(3, dtype=np.float64),
    )
    user_gyro_bias = np.array([args.gyro_x_bias, args.gyro_y_bias, args.gyro_z_bias], dtype=np.float64)
    user_acc_bias = np.array([args.acc_x_bias, args.acc_y_bias, args.acc_z_bias], dtype=np.float64)
    sensor_clock = SensorClock()

    last_t = None
    last_host_t = None
    last_print = 0.0
    min_print_period = 1.0 / max(args.rate, 0.1)

    print(f"Listening IMU from {args.ip}:{args.port}")
    print("Output: roll pitch yaw (deg), local xyz (m), vel (m/s), lin acc (m/s^2)")
    print(f"dt source: {args.dt_source}, ZUPT mode: {args.zupt_mode}")

    try:
        while True:
            imu = read_imu_sample(sock, args.ip, deadline_s=time.time() + 10.0)
            now = time.time()

            gyro_corr, accel_corr = corrected_imu(imu, calib, user_gyro_bias, user_acc_bias)

            if args.dt_source == "sensor":
                t_cur = sensor_clock.update(imu.get("sensor_time_sod"))
                if t_cur is None:
                    t_cur = now
            else:
                t_cur = now

            if last_t is not None:
                dt = t_cur - last_t
                if dt <= 0.0 or dt > 0.5:
                    dt = (now - last_host_t) if last_host_t is not None else 0.0
                ahrs.update(gyro_corr, accel_corr, dt)
                update_navigation(
                    nav,
                    ahrs.q,
                    accel_corr,
                    gyro_corr,
                    dt,
                    args.zupt_mode,
                    args.zupt_acc_thresh,
                    args.zupt_gyro_thresh,
                )
            last_t = t_cur
            last_host_t = now

            if now - last_print < min_print_period:
                continue
            last_print = now

            roll, pitch, yaw = quat_to_euler_deg(ahrs.q)
            px, py, pz = nav.pos_m
            vx, vy, vz = nav.vel_mps
            ax, ay, az = nav.lin_acc_world_mps2
            print(
                f"rpy[deg]=({roll:+7.2f},{pitch:+7.2f},{yaw:+8.2f}) "
                f"xyz[m]=({px:+8.3f},{py:+8.3f},{pz:+8.3f}) "
                f"v[m/s]=({vx:+7.3f},{vy:+7.3f},{vz:+7.3f}) "
                f"a[m/s^2]=({ax:+7.3f},{ay:+7.3f},{az:+7.3f})"
            )
    except TimeoutError as e:
        print(f"ERROR: {e}")
        print("Check lidar stream/IP/port and that packets are arriving continuously.")
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
