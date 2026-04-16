#!/usr/bin/env python3
import argparse
import socket
import struct
import time
from datetime import datetime
from pathlib import Path


def write_pcap(path: Path, packets):
    with path.open("wb") as f:
        # PCAP global header (little-endian, linktype 1 = Ethernet)
        f.write(struct.pack("<IHHIIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, payload in packets:
            ts_sec = int(ts)
            ts_usec = int((ts - ts_sec) * 1_000_000)
            incl_len = len(payload)
            orig_len = incl_len
            f.write(struct.pack("<IIII", ts_sec, ts_usec, incl_len, orig_len))
            f.write(payload)


def main():
    parser = argparse.ArgumentParser(
        description="Capture one short JT128 lidar frame window into a PCAP file."
    )
    parser.add_argument("--ip", default="192.168.1.201", help="Lidar source IP.")
    parser.add_argument("--port", type=int, default=2368, help="Lidar UDP data port.")
    parser.add_argument(
        "--duration",
        type=float,
        default=0.1,
        help="Capture duration in seconds after first packet.",
    )
    parser.add_argument(
        "--packets",
        type=int,
        default=0,
        help="If >0, stop after this many packets (overrides duration).",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Output .pcap path. Default: frame_YYYYmmdd_HHMMSS.pcap",
    )
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else Path(
        f"frame_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pcap"
    )

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", args.port))
    sock.settimeout(3.0)

    print(f"Listening on UDP {args.port}, waiting for source {args.ip} ...")
    packets = []

    # Wait for first packet from requested lidar IP
    while True:
        data, (src_ip, _src_port) = sock.recvfrom(65535)
        if src_ip == args.ip:
            t0 = time.time()
            packets.append((t0, data))
            break

    if args.packets > 0:
        while len(packets) < args.packets:
            data, (src_ip, _src_port) = sock.recvfrom(65535)
            if src_ip == args.ip:
                packets.append((time.time(), data))
    else:
        end_ts = t0 + max(args.duration, 0.001)
        while time.time() < end_ts:
            try:
                data, (src_ip, _src_port) = sock.recvfrom(65535)
            except socket.timeout:
                continue
            if src_ip == args.ip:
                packets.append((time.time(), data))

    sock.close()

    write_pcap(out_path, packets)
    span = packets[-1][0] - packets[0][0] if len(packets) > 1 else 0.0
    print(f"Saved {len(packets)} packets to: {out_path.resolve()}")
    print(f"Capture span: {span:.6f} s")


if __name__ == "__main__":
    main()
