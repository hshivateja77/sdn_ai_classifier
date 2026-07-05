#!/usr/bin/env python3
"""
traffic_simulator.py  ── Multi-Traffic Type Generator for SDN AI Testing
────────────────────────────────────────────────────────────────────────────────
Generates all 7 traffic types that the AI model was trained to classify:
  BROWSING, FT, STREAMING, VOIP, CHAT, MAIL, P2P

Each type uses realistic packet sizes, timing patterns, and byte volumes
that match the ISCX dataset's inter-arrival time signatures.

HOW TO USE (inside Mininet):
  mininet> h3 python3 traffic_simulator.py server &
  mininet> h1 python3 traffic_simulator.py client 10.0.0.3 <traffic_type>

Traffic types:  browsing | ft | streaming | voip | chat | mail | p2p | all
"""
import sys
import time
import socket
import random
import threading
import socketserver
import http.server
import io

SERVER_PORT = 9000

# ─────────────────────────────────────────────────────────────────────────────
# SERVER  ── single TCP echo/data server for all traffic types
# ─────────────────────────────────────────────────────────────────────────────
class DataHandler(socketserver.BaseRequestHandler):
    def handle(self):
        try:
            # Read the first 64 bytes to find out what traffic type the client wants
            header = self.request.recv(64).decode("utf-8", errors="ignore").strip()
            if header.startswith("FT"):
                size = int(header.split(":")[1])
                self.request.sendall(b"X" * size)

            elif header.startswith("STREAMING"):
                # Send chunks mimicking video at ~500KB/s, 15 chunks
                for _ in range(15):
                    chunk = b"V" * 8192   # 8KB chunk
                    self.request.sendall(chunk)
                    time.sleep(0.016)     # ~60fps pacing

            elif header.startswith("VOIP"):
                # Send small fixed-size UDP-like bursts regularly (G.711: 160B/20ms)
                for _ in range(50):
                    self.request.sendall(b"A" * 160)
                    time.sleep(0.020)     # 20ms exactly

            elif header.startswith("CHAT"):
                # Short message bursts with long reading pauses
                messages = [
                    b"Hey! How are you?",
                    b"I'm good, thanks!",
                    b"Did you see the game?",
                    b"Yes it was great!",
                    b"We should meet up.",
                    b"Sure, when?",
                    b"Friday works for me.",
                    b"Perfect! See you then!",
                    b"Bye!",
                    b"Bye!",
                ]
                for msg in messages:
                    self.request.sendall(msg)
                    time.sleep(random.uniform(0.8, 2.5))  # human typing delay

            elif header.startswith("MAIL"):
                # Large single payload (email with attachment)
                email_payload = (
                    b"From: alice@sdn-test.net\r\n"
                    b"To: bob@sdn-test.net\r\n"
                    b"Subject: Project Report - Q1 2025\r\n"
                    b"MIME-Version: 1.0\r\n"
                    b"Content-Type: multipart/mixed\r\n\r\n"
                    b"Please find the attached report.\r\n\r\n"
                    b"Best regards,\r\nAlice\r\n\r\n"
                    + b"B" * 25000     # ~25KB attachment
                )
                self.request.sendall(email_payload)

            elif header.startswith("P2P"):
                # Symmetric bidirectional exchange — client and server both send
                # large blocks back and forth (BitTorrent-like piece exchange)
                for _ in range(20):
                    piece = b"P" * 16384  # 16KB piece
                    self.request.sendall(piece)
                    time.sleep(random.uniform(0.05, 0.20))

            else:
                self.request.sendall(b"UNKNOWN_TRAFFIC_TYPE")

        except Exception:
            pass


def run_server():
    socketserver.TCPServer.allow_reuse_address = True
    with socketserver.ThreadingTCPServer(("", SERVER_PORT), DataHandler) as srv:
        print(f"🚀 Multi-Traffic Server started on port {SERVER_PORT}")
        print(f"   Supports: FT | STREAMING | VOIP | CHAT | MAIL | P2P")
        srv.serve_forever()


# ─────────────────────────────────────────────────────────────────────────────
# CLIENT TRAFFIC GENERATORS  ── one function per traffic type
# ─────────────────────────────────────────────────────────────────────────────

def send_ft(host):
    """File Transfer: one large continuous data stream (like scp / FTP)."""
    print("\n📁 [FT] Starting File Transfer simulation...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    transfer_size = 200_000  # 200 KB
    s.sendall(f"FT:{transfer_size}".encode().ljust(64))
    received = 0
    while received < transfer_size:
        chunk = s.recv(65536)
        if not chunk:
            break
        received += len(chunk)
    s.close()
    print(f"  ✅ FT done — received {received:,} bytes")
    print(f"  👀 Expect: FT → 📁 LOW PRIORITY")


def send_streaming(host):
    """Video Streaming: regular-interval fixed-size chunks (like Netflix/YouTube)."""
    print("\n🎥 [STREAMING] Starting Video Streaming simulation...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    s.sendall(b"STREAMING".ljust(64))
    received = 0
    chunks   = 0
    while True:
        chunk = s.recv(16384)
        if not chunk:
            break
        received += len(chunk)
        chunks   += 1
    s.close()
    print(f"  ✅ STREAMING done — {chunks} chunks, {received:,} bytes")
    print(f"  👀 Expect: STREAMING → 🎥 MEDIUM PRIORITY")


def send_voip(host):
    """VoIP: tiny 160-byte packets every 20ms (G.711 codec pattern)."""
    print("\n📞 [VOIP] Starting VoIP simulation (50 packets × 160 bytes @ 20ms)...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    s.sendall(b"VOIP".ljust(64))
    received = 0
    pkts     = 0
    while True:
        pkt = s.recv(256)
        if not pkt:
            break
        # Client also sends back (bidirectional VoIP)
        s.sendall(b"A" * 160)
        received += len(pkt)
        pkts     += 1
    s.close()
    print(f"  ✅ VOIP done — {pkts} packets, {received:,} bytes")
    print(f"  👀 Expect: VOIP → 📞 HIGH PRIORITY")


def send_chat(host):
    """Chat: short irregular messages with human-speed typing delays."""
    print("\n💬 [CHAT] Starting Chat simulation (10 messages with typing delays)...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    # Also send from client side
    client_msgs = [
        b"Hello there!", b"What's up?", b"Working on SDN project",
        b"How's the demo going?", b"Great!",
    ]
    s.sendall(b"CHAT".ljust(64))
    received = 0
    # Send client messages with realistic delays
    for msg in client_msgs:
        time.sleep(random.uniform(1.0, 3.0))  # typing delay
        s.sendall(msg)
    # Receive server replies
    s.settimeout(10)
    try:
        while True:
            data = s.recv(256)
            if not data:
                break
            received += len(data)
    except socket.timeout:
        pass
    s.close()
    print(f"  ✅ CHAT done — {received:,} bytes received")
    print(f"  👀 Expect: CHAT → 📞 HIGH PRIORITY")


def send_mail(host):
    """Email: one medium burst (send/receive email with attachment)."""
    print("\n📧 [MAIL] Starting Email simulation...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    # Send SMTP-style conversation
    smtp_conversation = (
        b"EHLO sdn-client.net\r\n"
        b"MAIL FROM:<alice@test.net>\r\n"
        b"RCPT TO:<bob@test.net>\r\n"
        b"DATA\r\n"
        b"Subject: SDN AI Project Update\r\n\r\n"
        b"Hi Bob,\n\nThe SDN AI classifier is working great!\n"
        b"Random Forest achieved 92.95% accuracy.\n\n"
        b"Best,\nAlice\r\n.\r\n"
        + b"M" * 15000   # 15KB body
    )
    s.sendall(b"MAIL".ljust(64))
    s.sendall(smtp_conversation)
    received = 0
    s.settimeout(5)
    try:
        while True:
            data = s.recv(65536)
            if not data:
                break
            received += len(data)
    except socket.timeout:
        pass
    s.close()
    print(f"  ✅ MAIL done — {received:,} bytes received")
    print(f"  👀 Expect: MAIL → 🌐 NORMAL")


def send_p2p(host):
    """P2P: symmetric bidirectional exchange with irregular timing (BitTorrent-like)."""
    print("\n🔗 [P2P] Starting P2P simulation (20 symmetric piece exchanges)...")
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.connect((host, SERVER_PORT))
    s.sendall(b"P2P".ljust(64))
    received = 0
    pieces   = 0
    # Client also uploads pieces (P2P is symmetric)
    def uploader():
        for _ in range(20):
            s.sendall(b"P" * 8192)
            time.sleep(random.uniform(0.05, 0.15))
    t = threading.Thread(target=uploader, daemon=True)
    t.start()
    s.settimeout(15)
    try:
        while True:
            chunk = s.recv(65536)
            if not chunk:
                break
            received += len(chunk)
            pieces   += 1
    except socket.timeout:
        pass
    s.close()
    print(f"  ✅ P2P done — {pieces} pieces, {received:,} bytes")
    print(f"  👀 Expect: P2P → 📁 LOW PRIORITY")


def send_browsing(host):
    """Web Browsing: multiple small HTTP-style requests with reading pauses."""
    print("\n🌐 [BROWSING] Starting Web Browsing simulation...")
    # Reuse HTTP-based approach via Python's http client
    import urllib.request
    http_port = 8080
    pages = ["/", "/about", "/products", "/style.css", "/app.js",
             "/data.json", "/search", "/logo.png"]
    base  = f"http://{host}:{http_port}"
    total = 0
    for page in pages:
        try:
            with urllib.request.urlopen(base + page, timeout=5) as r:
                data   = r.read()
                total += len(data)
                print(f"  ✅ GET {page:<15s} {len(data):5d} bytes")
        except Exception as e:
            print(f"  ⚠️  GET {page}: {e}")
        time.sleep(random.uniform(0.1, 0.4))
    print(f"  ✅ BROWSING done — {total:,} bytes total")
    print(f"  👀 Expect: BROWSING → 🌐 NORMAL")


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────
TRAFFIC_TYPES = {
    "browsing":  send_browsing,
    "ft":        send_ft,
    "streaming": send_streaming,
    "voip":      send_voip,
    "chat":      send_chat,
    "mail":      send_mail,
    "p2p":       send_p2p,
}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Server: python3 traffic_simulator.py server")
        print("  Client: python3 traffic_simulator.py client <server_ip> <traffic_type>")
        print(f"\nTraffic types: {' | '.join(TRAFFIC_TYPES)} | all")
        sys.exit(1)

    mode = sys.argv[1].lower()

    if mode == "server":
        # Also start HTTP server for browsing traffic on port 8080
        import subprocess, os
        print("🌐 Also exposing HTTP server on :8080 for BROWSING traffic")
        http_proc = subprocess.Popen(
            ["python3", "-m", "http.server", "8080"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        run_server()

    elif mode == "client":
        if len(sys.argv) < 4:
            print("❌ Usage: python3 traffic_simulator.py client <ip> <type>")
            print(f"   Types: {' | '.join(TRAFFIC_TYPES)} | all")
            sys.exit(1)

        server_ip   = sys.argv[2]
        traffic_type = sys.argv[3].lower()

        print(f"\n{'='*55}")
        print(f"  SDN AI Traffic Simulator — target: {server_ip}")
        print(f"  Traffic type: {traffic_type.upper()}")
        print(f"{'='*55}")
        print(f"  ⚠️  Watch your Ryu terminal for AI classifications!")
        print(f"{'='*55}")

        if traffic_type == "all":
            for name, fn in TRAFFIC_TYPES.items():
                fn(server_ip)
                print(f"\n  ⏳ Waiting 8s for AI to classify and flow to expire...\n")
                time.sleep(8)
        elif traffic_type in TRAFFIC_TYPES:
            TRAFFIC_TYPES[traffic_type](server_ip)
        else:
            print(f"❌ Unknown type '{traffic_type}'")
            print(f"   Valid types: {' | '.join(TRAFFIC_TYPES)} | all")
            sys.exit(1)

        print(f"\n{'='*55}")
        print(f"  ✅ Simulation complete!")
        print(f"  Check Ryu terminal for final classifications.")
        print(f"{'='*55}")
