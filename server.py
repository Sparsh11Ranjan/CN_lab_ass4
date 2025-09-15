#!/usr/bin/env python3
"""
UDP Video Streaming Server (debug-friendly)

Usage examples:
    # Webcam -> default client 127.0.0.1:5000
    python server.py

    # Stream a video file sample-5s.mp4
    python server.py sample-5s.mp4

    # Show a local preview window while streaming (helpful to confirm frames are read)
    python server.py --preview

    # Force sending to another machine (replace <CLIENT_IP>)
    python server.py --ip <CLIENT_IP> --port 5000 sample-5s.mp4

    # Quick test mode (read frames only, no sending)
    python server.py --test-read sample-5s.mp4
"""
import argparse
import socket
import cv2
import struct
import math
import time
import sys
from typing import Union

CHUNK_SIZE = 4096
HEADER_FORMAT = '!IHH'   # frame_id (4 bytes), chunk_id (2 bytes), total_chunks (2 bytes)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)

def open_capture(source: Union[str, int]):
    """Open a cv2.VideoCapture from numeric index or file path."""
    try:
        src = int(source)  # if user passed "0", "1", etc.
    except Exception:
        src = source
    cap = cv2.VideoCapture(src)
    return cap

def send_video(video_source, target_ip, target_port, fps=None, preview=False, test_read=False):
    cap = open_capture(video_source)

    if not cap.isOpened():
        print(f"[ERROR] Cannot open video source: {video_source}")
        return

    # display some info about source
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    print(f"[INFO] Opened source: {video_source} | resolution: {width}x{height} | source_fps: {src_fps}")

    if fps is None:
        fps = src_fps if src_fps and not math.isnan(src_fps) else 25.0
    frame_interval = 1.0 / fps if fps > 0 else 1.0 / 25.0

    sock = None
    addr = None
    if not test_read:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        addr = (target_ip, target_port)
        print(f"[INFO] Will send UDP to {addr}")

    frame_id = 0
    sent_frames = 0
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("[INFO] Cannot fetch frame (ret=False). Either end of file or camera problem.")
                break

            # optionally show local preview so you KNOW frames are being grabbed
            if preview:
                try:
                    cv2.imshow("Server Preview (press q to stop preview)", frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("[INFO] Preview stopped by user.")
                        # continue streaming (don't break) unless user explicitly used test_read to stop
                        if test_read:
                            break
                except cv2.error as e:
                    # Some headless environments can't open windows
                    print("[WARNING] Cannot open preview window:", e)
                    preview = False

            # encode to JPEG
            encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 80]
            ok, encimg = cv2.imencode('.jpg', frame, encode_param)
            if not ok:
                print(f"[WARNING] Frame {frame_id}: JPEG encode failed, skipping frame.")
                frame_id = (frame_id + 1) & 0xFFFFFFFF
                continue

            data = encimg.tobytes()
            total_len = len(data)
            payload_per_chunk = CHUNK_SIZE - HEADER_SIZE
            total_chunks = math.ceil(total_len / payload_per_chunk) if payload_per_chunk > 0 else 1

            # quick debug prints (every 30 frames)
            if frame_id % 30 == 0:
                print(f"[DEBUG] frame_id={frame_id} len={total_len} chunks={total_chunks}")

            # if test_read mode, don't send; just count and continue
            if test_read:
                sent_frames += 1
                frame_id = (frame_id + 1) & 0xFFFFFFFF
                # throttle to avoid busy-looping
                time.sleep(frame_interval)
                continue

            # send chunks over UDP
            for chunk_id in range(total_chunks):
                start = chunk_id * payload_per_chunk
                end = min(start + payload_per_chunk, total_len)
                chunk = data[start:end]
                header = struct.pack(HEADER_FORMAT, frame_id, chunk_id, total_chunks)
                packet = header + chunk
                try:
                    sock.sendto(packet, addr)
                except Exception as e:
                    print(f"[ERROR] sendto failed for frame {frame_id} chunk {chunk_id}: {e}")
                    break

            sent_frames += 1
            frame_id = (frame_id + 1) & 0xFFFFFFFF

            # pacing for FPS
            time.sleep(frame_interval)

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        cap.release()
        if sock:
            sock.close()
        if preview:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
        print(f"[INFO] Server done. Frames processed/sent (approx): {sent_frames}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UDP Video Streaming Server (debuggable)")
    parser.add_argument("source", nargs="?", default="0", help="Video source (default 0 for webcam) or path to file")
    parser.add_argument("--ip", default="127.0.0.1", help="Target client IP (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=5000, help="Target client port (default 5000)")
    parser.add_argument("--fps", type=float, default=None, help="Force FPS (optional)")
    parser.add_argument("--preview", action="store_true", help="Show a local preview window (help debug)")
    parser.add_argument("--test-read", action="store_true", help="Only read frames, do not send (useful to validate source)")
    args = parser.parse_args()

    send_video(args.source, args.ip, args.port, fps=args.fps, preview=args.preview, test_read=args.test_read)
