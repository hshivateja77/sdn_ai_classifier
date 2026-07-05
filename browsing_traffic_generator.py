#!/usr/bin/env python3
"""
browsing_traffic_generator.py
────────────────────────────────────────────────────────────────────────────────
Simulates realistic Web Browsing traffic inside a Mininet virtual network.

HOW TO USE:
  1. Start Ryu controller  (Terminal 1)
  2. Start Mininet         (Terminal 2)  → sudo python3 sdn_topology.py
  3. Inside mininet> prompt run:
       mininet> h3 python3 browsing_traffic_generator.py server &
       mininet> h1 python3 browsing_traffic_generator.py client 10.0.0.3

WHAT IT CREATES:
  Server (h3): A realistic web server with multiple file types and sizes
               so the client makes many separate HTTP requests, exactly
               like a real browser loading a web page with CSS / JS / images.

  Client (h1): Makes 8 sequential HTTP requests with realistic delays between
               them (50-200ms), simulating a human clicking through pages.
               Each request uses a different URL path and Accept header so the
               traffic flow has high IAT variance — the key feature that helps
               the AI correctly identify this as BROWSING (not FT or STREAMING).
"""

import sys
import time
import random
import http.server
import socketserver
import urllib.request
import threading
import io


# ─── FAKE WEBSITE CONTENT ────────────────────────────────────────────────────
# Each page is a different size to create realistic packet-size variance

PAGES = {
    "/": b"""<!DOCTYPE html>
<html><head><title>SDN Test Site</title></head>
<body><h1>Welcome to the SDN AI Test Network!</h1>
<p>This page is served by h3 and is being classified by the Ryu AI engine.</p>
<p>Click <a href="/about">About</a> | <a href="/products">Products</a></p>
</body></html>""",

    "/about": b"""<!DOCTYPE html>
<html><head><title>About - SDN Test Site</title></head>
<body><h1>About Us</h1>
<p>Lorem ipsum dolor sit amet, consectetur adipiscing elit. Sed do eiusmod 
tempor incididunt ut labore et dolore magna aliqua. Ut enim ad minim veniam,
quis nostrud exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat.</p>
<p>Duis aute irure dolor in reprehenderit in voluptate velit esse cillum dolore
eu fugiat nulla pariatur. Excepteur sint occaecat cupidatat non proident.</p>
</body></html>""",

    "/products": b"""<!DOCTYPE html>
<html><head><title>Products - SDN Test Site</title></head>
<body><h1>Our Products</h1>
<ul>
  <li>SDN Controller Pro - $199</li>
  <li>AI Traffic Analyzer - $299</li>
  <li>Network Security Suite - $499</li>
  <li>QoS Management Tool - $149</li>
  <li>Packet Inspector - $99</li>
</ul>
</body></html>""",

    "/style.css": b"""body { font-family: Arial, sans-serif; margin: 0; padding: 20px; }
h1 { color: #333; border-bottom: 2px solid #007bff; }
p  { line-height: 1.6; color: #555; }
a  { color: #007bff; text-decoration: none; }
ul { margin: 10px 0; padding-left: 20px; }
li { margin: 8px 0; }
.container { max-width: 1200px; margin: 0 auto; }
.header    { background: #007bff; color: white; padding: 15px; }
.footer    { background: #f8f9fa; padding: 10px; text-align: center; }""",

    "/app.js": b"""// Simple web application script
document.addEventListener('DOMContentLoaded', function() {
    console.log('SDN Test Site loaded');
    var links = document.querySelectorAll('a');
    links.forEach(function(link) {
        link.addEventListener('click', function(e) {
            console.log('Navigating to:', this.href);
        });
    });
    // Simulate dynamic content loading
    setTimeout(function() {
        console.log('Dynamic content loaded after 100ms');
    }, 100);
});""",

    "/logo.png": bytes([0x89, 0x50, 0x4E, 0x47] + [random.randint(0, 255)
                        for _ in range(1200)]),  # fake PNG bytes

    "/data.json": b'{"status":"ok","version":"1.0","nodes":3,"switches":2,'
                  b'"ai_model":"RandomForest","accuracy":0.9295,"features":32,'
                  b'"categories":["BROWSING","FT","P2P","STREAMING","VOIP","CHAT","MAIL"]}',

    "/search": b"""<!DOCTYPE html>
<html><head><title>Search Results</title></head>
<body><h1>Search Results for: SDN AI</h1>
<div class="result"><h3>Result 1: Real-Time AI Traffic Classification</h3>
<p>Advanced SDN controller with Machine Learning classification...</p></div>
<div class="result"><h3>Result 2: OpenFlow Protocol Overview</h3>
<p>OpenFlow enables programmatic control of network forwarding...</p></div>
<div class="result"><h3>Result 3: Ryu SDN Framework</h3>
<p>Ryu is a component-based software defined networking framework...</p></div>
</body></html>""",
}


# ─── SERVER ───────────────────────────────────────────────────────────────────
class BrowsingHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        content = PAGES.get(self.path, b"<html><body><h1>404 Not Found</h1></body></html>")
        status  = 200 if self.path in PAGES else 404
        ctype   = ("text/css"         if self.path.endswith(".css")  else
                   "application/javascript" if self.path.endswith(".js")   else
                   "application/json" if self.path.endswith(".json") else
                   "image/png"        if self.path.endswith(".png")  else
                   "text/html")
        self.send_response(status)
        self.send_header("Content-Type",   ctype)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control",  "no-cache")
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, fmt, *args):
        print(f"  [SERVER] {self.address_string()} → {args[0]}")


def run_server(port=8080):
    with socketserver.TCPServer(("", port), BrowsingHandler) as httpd:
        print(f"🌐 Web Server started on port {port}")
        print(f"   Serving {len(PAGES)} unique pages — ready for browsing simulation!\n")
        httpd.serve_forever()


# ─── CLIENT ───────────────────────────────────────────────────────────────────
def run_client(server_ip: str, port: int = 8080, rounds: int = 3):
    """
    Simulates a human browsing session:
    - Makes multiple short HTTP requests
    - Pauses between requests (like a human reading a page)
    - Uses different Accept headers and URLs each time
    - Creates high IAT variance → AI classifies as BROWSING
    """
    base_url = f"http://{server_ip}:{port}"

    # Simulate a typical browsing session: landing page → css/js → content pages
    session = [
        ("/",          "text/html",               "Loading homepage..."),
        ("/style.css", "text/css",                "Fetching stylesheet..."),
        ("/app.js",    "application/javascript",  "Fetching JavaScript..."),
        ("/logo.png",  "image/png",               "Loading logo image..."),
        ("/about",     "text/html",               "Reading About page..."),
        ("/products",  "text/html",               "Browsing Products page..."),
        ("/data.json", "application/json",        "Fetching dynamic data..."),
        ("/search",    "text/html",               "Viewing search results..."),
    ]

    print(f"🖥️  Browsing simulator started → target: {base_url}")
    print(f"   Simulating {rounds} full browsing session(s)...\n")

    total_bytes = 0
    total_reqs  = 0

    for r in range(1, rounds + 1):
        print(f"  ── Session {r}/{rounds} ────────────────────────")
        for path, accept, label in session:
            url = base_url + path
            req = urllib.request.Request(
                url,
                headers={
                    "Accept":          accept,
                    "Accept-Language": "en-US,en;q=0.9",
                    "User-Agent":      "Mozilla/5.0 (SDN-Test-Browser/1.0)",
                    "Connection":      "keep-alive",
                }
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    data         = resp.read()
                    total_bytes += len(data)
                    total_reqs  += 1
                    print(f"  ✅ {label:40s} {len(data):6d} bytes")
            except Exception as e:
                print(f"  ❌ {path}: {e}")

            # Realistic human reading delay between page requests (50–300ms)
            delay = random.uniform(0.05, 0.30)
            time.sleep(delay)

        # Pause between sessions (like switching browser tabs)
        if r < rounds:
            pause = random.uniform(0.5, 1.5)
            print(f"\n  💤 Pausing {pause:.1f}s between sessions...\n")
            time.sleep(pause)

    print(f"\n{'='*55}")
    print(f"  📊 Session complete!")
    print(f"  Total requests  : {total_reqs}")
    print(f"  Total bytes     : {total_bytes:,}")
    print(f"  Avg per request : {total_bytes // max(total_reqs, 1):,} bytes")
    print(f"{'='*55}")
    print(f"\n  👀 Check your Ryu terminal — the AI should have")
    print(f"     classified this connection as BROWSING → 🌐 NORMAL")


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Server: python3 browsing_traffic_generator.py server")
        print("  Client: python3 browsing_traffic_generator.py client <server_ip>")
        sys.exit(1)

    mode = sys.argv[1].lower()

    if mode == "server":
        run_server(port=8080)

    elif mode == "client":
        if len(sys.argv) < 3:
            print("❌ Please provide server IP address.")
            print("   Example: python3 browsing_traffic_generator.py client 10.0.0.3")
            sys.exit(1)
        server_ip = sys.argv[2]
        port      = int(sys.argv[3]) if len(sys.argv) > 3 else 8080
        rounds    = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        run_client(server_ip, port, rounds)

    else:
        print(f"❌ Unknown mode '{mode}'. Use 'server' or 'client'.")
        sys.exit(1)
