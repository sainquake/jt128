#!/usr/bin/env python3
import argparse
import socket
import struct
import time
from datetime import datetime, timezone


def parse_imu_from_payload(payload: bytes):
    # JT128 point cloud UDP payload is 1100 bytes: PreHeader+Header+Body+Tail.
    # Tail starts at byte 1044 and is 56 bytes long.
    if len(payload) < 1100:
        return None
    if payload[0] != 0xEE or payload[1] != 0xFF:
        return None

    tail = payload[1044:1100]

    # Fields in tail (little-endian), according to JT128 manual.
    # [0:11] reserved
    working_mode = tail[11]
    return_mode = tail[12]
    motor_speed_raw = struct.unpack_from("<H", tail, 13)[0]  # 0.1 RPM units
    dt = tail[15:21]  # year-1900, month, day, hour, minute, second
    timestamp_us = struct.unpack_from("<I", tail, 21)[0]
    factory_info = tail[25]
    udp_seq = struct.unpack_from("<I", tail, 26)[0]

    imu_temp_raw = struct.unpack_from("<h", tail, 30)[0]
    accel_unit_factor = struct.unpack_from("<H", tail, 32)[0]
    gyro_unit_factor = struct.unpack_from("<H", tail, 34)[0]
    # [36:40] reserved

    ax_raw = struct.unpack_from("<h", tail, 40)[0]
    ay_raw = struct.unpack_from("<h", tail, 42)[0]
    az_raw = struct.unpack_from("<h", tail, 44)[0]
    gx_raw = struct.unpack_from("<h", tail, 46)[0]
    gy_raw = struct.unpack_from("<h", tail, 48)[0]
    gz_raw = struct.unpack_from("<h", tail, 50)[0]
    # [52:56] tail CRC

    imu_temp_c = imu_temp_raw * 0.01

    # Accel unit: 0.001 mg * factor per LSB.
    accel_mg_per_lsb = accel_unit_factor * 0.001
    ax_mg = ax_raw * accel_mg_per_lsb
    ay_mg = ay_raw * accel_mg_per_lsb
    az_mg = az_raw * accel_mg_per_lsb
    ax_g = ax_mg / 1000.0
    ay_g = ay_mg / 1000.0
    az_g = az_mg / 1000.0

    # Gyro unit: 0.01 mdps * factor per LSB = factor * 1e-5 dps per LSB.
    gyro_dps_per_lsb = gyro_unit_factor * 1e-5
    gx_dps = gx_raw * gyro_dps_per_lsb
    gy_dps = gy_raw * gyro_dps_per_lsb
    gz_dps = gz_raw * gyro_dps_per_lsb

    year = 1900 + dt[0]
    date_text = f"{year:04d}-{dt[1]:02d}-{dt[2]:02d} {dt[3]:02d}:{dt[4]:02d}:{dt[5]:02d}.{timestamp_us:06d}"
    sensor_time_sod = dt[3] * 3600.0 + dt[4] * 60.0 + dt[5] + timestamp_us * 1e-6

    sensor_unix_time = None
    try:
        sensor_unix_time = datetime(
            year=year,
            month=int(dt[1]),
            day=int(dt[2]),
            hour=int(dt[3]),
            minute=int(dt[4]),
            second=int(dt[5]),
            microsecond=int(timestamp_us),
            tzinfo=timezone.utc,
        ).timestamp()
    except ValueError:
        sensor_unix_time = None

    return {
        "working_mode": working_mode,
        "return_mode": return_mode,
        "motor_rpm": motor_speed_raw / 10.0,
        "datetime_utc": date_text,
        "udp_seq": udp_seq,
        "factory_info": factory_info,
        "date_fields": {
            "year": year,
            "month": int(dt[1]),
            "day": int(dt[2]),
            "hour": int(dt[3]),
            "minute": int(dt[4]),
            "second": int(dt[5]),
            "microsecond": int(timestamp_us),
        },
        "sensor_time_sod": sensor_time_sod,
        "sensor_unix_time": sensor_unix_time,
        "temp_c": imu_temp_c,
        "accel_g": (ax_g, ay_g, az_g),
        "gyro_dps": (gx_dps, gy_dps, gz_dps),
        "accel_unit_factor": accel_unit_factor,
        "gyro_unit_factor": gyro_unit_factor,
    }


def main():
    parser = argparse.ArgumentParser(description="Read JT128 IMU fields from live UDP packets.")
    parser.add_argument("--ip", default="192.168.1.201", help="JT128 source IP")
    parser.add_argument("--port", type=int, default=2368, help="JT128 point cloud UDP port")
    parser.add_argument(
        "--rate",
        type=float,
        default=10.0,
        help="Console output rate limit (lines per second)",
    )
    args = parser.parse_args()

    min_period = 1.0 / max(args.rate, 0.1)
    last_print_ts = 0.0

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(1.0)

    print(f"Listening IMU from {args.ip}:{args.port} (Ctrl+C to stop)")

    try:
        while True:
            payload, (src_ip, _src_port) = sock.recvfrom(65535)
            if src_ip != args.ip:
                continue

            imu = parse_imu_from_payload(payload)
            if imu is None:
                continue

            now = time.time()
            if now - last_print_ts < min_period:
                continue
            last_print_ts = now

            ax, ay, az = imu["accel_g"]
            gx, gy, gz = imu["gyro_dps"]
            print(
                f"seq={imu['udp_seq']:10d} utc={imu['datetime_utc']} "
                f"temp={imu['temp_c']:7.2f}C rpm={imu['motor_rpm']:6.1f} "
                f"acc[g]=({ax:+.4f},{ay:+.4f},{az:+.4f}) "
                f"gyro[dps]=({gx:+.3f},{gy:+.3f},{gz:+.3f})"
            )
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()


if __name__ == "__main__":
    main()
