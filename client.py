"""
UDP Video Streaming Client (fixed window handling for Windows)

Usage:
    python client.py
    python client.py --port 6000
"""
import socket
import cv2
import numpy as np
import struct
import argparse
import time

HEADER_FORMAT = '!IHH'   # frame_id (4), chunk_id (2), total_chunks (2)
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)
BUFFER_SIZE = 65535      # UDP receive buffer size

def run_client(bind_ip, bind_port, display_window_name="UDP Stream Receiver"):
    # Create and bind socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((bind_ip, bind_port))
    sock.settimeout(1.0)   # short timeout to allow responsive checks

    # IMPORTANT: create the named window BEFORE calling getWindowProperty (Windows OpenCV quirk)
    cv2.namedWindow(display_window_name, cv2.WINDOW_NORMAL)

    print(f"[INFO] Listening on {bind_ip}:{bind_port} ... (press 'q' in display window to quit)")

    frames = {}  # frame_id -> {"chunks": {...}, "total_chunks": n, "first_arrival": ts}
    last_frame_time = time.time()

    try:
        while True:
            # Try receiving a packet (with timeout)
            try:
                packet, addr = sock.recvfrom(BUFFER_SIZE)
            except socket.timeout:
                # If window has been closed by the user, exit gracefully
                try:
                    # getWindowProperty returns -1 if window was closed (but can raise if invalid)
                    prop = cv2.getWindowProperty(display_window_name, cv2.WND_PROP_VISIBLE)
                    if prop < 1:
                        print("[INFO] Display window closed by user. Exiting.")
                        break
                except cv2.error:
                    # On some OpenCV builds this may raise if window is gone; treat as closed
                    print("[INFO] Display window not available. Exiting.")
                    break
                continue

            if len(packet) <= HEADER_SIZE:
                # ignore too-small packets
                continue

            header = packet[:HEADER_SIZE]
            payload = packet[HEADER_SIZE:]

            try:
                frame_id, chunk_id, total_chunks = struct.unpack(HEADER_FORMAT, header)
            except struct.error:
                # bad header; skip
                continue

            # create frame entry if missing
            if frame_id not in frames:
                frames[frame_id] = {
                    "chunks": {},
                    "total_chunks": total_chunks,
                    "first_arrival": time.time()
                }

            frames[frame_id]["chunks"][chunk_id] = payload
            # ensure total_chunks stored
            frames[frame_id]["total_chunks"] = total_chunks or frames[frame_id]["total_chunks"]

            # if complete, reassemble in order
            meta = frames[frame_id]
            if meta["total_chunks"] > 0 and len(meta["chunks"]) >= meta["total_chunks"]:
                expected = meta["total_chunks"]
                frame_bytes = bytearray()
                missing = False
                for i in range(expected):
                    piece = meta["chunks"].get(i)
                    if piece is None:
                        missing = True
                        break
                    frame_bytes.extend(piece)

                if not missing:
                    arr = np.frombuffer(frame_bytes, dtype=np.uint8)
                    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if img is None:
                        print(f"[WARNING] Failed to decode frame {frame_id}.")
                    else:
                        cv2.imshow(display_window_name, img)
                        last_frame_time = time.time()

                        # check for 'q' keypress; this also processes GUI events
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            print("[INFO] 'q' pressed. Exiting.")
                            break
                else:
                    # drop frame if missing parts
                    pass

                # remove the frame from buffer
                try:
                    del frames[frame_id]
                except KeyError:
                    pass

            # cleanup old incomplete frames older than 5 seconds
            now = time.time()
            stale = [fid for fid, m in frames.items() if now - m["first_arrival"] > 5.0]
            for fid in stale:
                del frames[fid]

    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    finally:
        sock.close()
        cv2.destroyAllWindows()
        print("[INFO] Client shutdown.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UDP Video Streaming Client")
    parser.add_argument("--ip", default="0.0.0.0", help="Bind IP (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=5000, help="Bind port (default 5000)")
    args = parser.parse_args()

    run_client(args.ip, args.port)
