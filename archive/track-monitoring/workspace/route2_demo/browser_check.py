"""Exercise the offline HTML in an isolated headless Chromium profile via CDP."""
import base64
import hashlib
import json
from pathlib import Path
import socket
import struct
import subprocess
import time
import urllib.request
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent


class WebSocket:
    def __init__(self, url):
        parsed = urlparse(url)
        self.sock = socket.create_connection((parsed.hostname, parsed.port), timeout=15)
        self.sock.settimeout(15)
        self.buffer = b''
        key = base64.b64encode(b'route2-demo-check').decode()
        request = f'GET {parsed.path} HTTP/1.1\r\nHost: {parsed.hostname}:{parsed.port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n'
        self.sock.sendall(request.encode())
        header = b''
        while b'\r\n\r\n' not in header:
            header += self.sock.recv(4096)
        head, self.buffer = header.split(b'\r\n\r\n', 1)
        assert head.split(b'\r\n', 1)[0].split()[1] == b'101', head
        expected = base64.b64encode(hashlib.sha1((key + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').encode()).digest())
        assert expected in head, 'Invalid websocket handshake accept'
        self.counter = 0
        self.events = []

    def receive(self, count):
        while len(self.buffer) < count:
            part = self.sock.recv(max(4096, count - len(self.buffer)))
            if not part:
                raise ConnectionError('DevTools websocket closed')
            self.buffer += part
        result, self.buffer = self.buffer[:count], self.buffer[count:]
        return result

    def read(self):
        first, second = self.receive(2)
        length = second & 127
        if length == 126:
            length = struct.unpack('!H', self.receive(2))[0]
        elif length == 127:
            length = struct.unpack('!Q', self.receive(8))[0]
        mask = self.receive(4) if second & 128 else None
        data = self.receive(length)
        if mask:
            data = bytes(v ^ mask[i % 4] for i, v in enumerate(data))
        if first & 15 == 8:
            raise ConnectionError('DevTools websocket close frame')
        if first & 15 != 1:
            return self.read()
        return json.loads(data)

    def call(self, method, params=None):
        self.counter += 1
        request = json.dumps({'id': self.counter, 'method': method, 'params': params or {}}).encode()
        mask = b'R2QA'
        length = len(request)
        header = bytes([0x81, 0x80 | length]) if length < 126 else bytes([0x81, 0x80 | 126]) + struct.pack('!H', length)
        if length >= 65536:
            header = bytes([0x81, 0x80 | 127]) + struct.pack('!Q', length)
        self.sock.sendall(header + mask + bytes(v ^ mask[i % 4] for i, v in enumerate(request)))
        while True:
            response = self.read()
            if response.get('id') == self.counter:
                if 'error' in response:
                    raise RuntimeError(response['error'])
                return response.get('result', {})
            self.events.append(response)

    def evaluate(self, expression):
        result = self.call('Runtime.evaluate', {'expression': expression, 'returnByValue': True, 'awaitPromise': True})
        if 'exceptionDetails' in result:
            raise RuntimeError(result['exceptionDetails'])
        return result.get('result', {}).get('value')


def main():
    latest = json.loads((HERE / 'latest_run.json').read_text(encoding='utf-8'))
    run = HERE / latest['run_path']
    candidates = [Path('C:/Program Files/Google/Chrome/Application/chrome.exe'),
                  Path('C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe')]
    browser = next(p for p in candidates if p.exists())
    profile = HERE / 'browser_qa' / f'profile_{int(time.time())}'
    profile.mkdir(parents=True)
    process = subprocess.Popen([str(browser), '--headless=new', '--disable-gpu', '--no-first-run',
                                '--no-default-browser-check', '--remote-debugging-port=0',
                                f'--user-data-dir={profile}', 'about:blank'],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               creationflags=subprocess.CREATE_NO_WINDOW)
    ws = None
    try:
        port_file = profile / 'DevToolsActivePort'
        for _ in range(100):
            if port_file.exists():
                break
            if process.poll() is not None:
                raise RuntimeError(f'Headless browser exited: {process.returncode}')
            time.sleep(.2)
        port = int(port_file.read_text().splitlines()[0])
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/json/list') as response:
            tabs = json.load(response)
        ws = WebSocket(next(t['webSocketDebuggerUrl'] for t in tabs if t['type'] == 'page'))
        ws.call('Runtime.enable')
        ws.call('Page.enable')
        ws.call('Emulation.setDeviceMetricsOverride', {'width': 1360, 'height': 1080, 'deviceScaleFactor': 1, 'mobile': False})
        ws.call('Page.navigate', {'url': (run / 'demo.html').as_uri()})
        for _ in range(100):
            if ws.evaluate('Boolean(window.DEMO_READY)'):
                break
            time.sleep(.15)
        assert ws.evaluate('Boolean(window.DEMO_READY)'), 'Dashboard did not initialize'
        initial = ws.evaluate("({plots:document.querySelectorAll('.js-plotly-plot').length,version:document.getElementById('version').value,available:document.getElementById('available').textContent})")
        assert initial['plots'] == 4 and initial['version'] == 'v2'
        interactions = []
        for version in ['v0', 'v1', 'v2']:
            for feature in ['log_rms_z', 'log_crest_x', 'log_coch_mid_z']:
                result = ws.evaluate(f"""(()=>{{document.getElementById('version').value='{version}';document.getElementById('version').dispatchEvent(new Event('change'));document.getElementById('feature').value='{feature}';document.getElementById('feature').dispatchEvent(new Event('change'));return {{version:document.getElementById('version').value,unitCount:document.getElementById('unit').options.length,effect:document.getElementById('effect-note').textContent}};}})()""")
                assert result['effect']
                interactions.append(result)
        unavailable = ws.evaluate("(()=>{document.getElementById('unit').value='C02';document.getElementById('unit').dispatchEvent(new Event('change'));return {coverage:document.getElementById('coverage-note').textContent,effect:document.getElementById('effect-note').textContent,observations:document.getElementById('raw-plot').data.reduce((n,t)=>n+t.x.length,0)};})()")
        assert unavailable['observations'] > 0, 'Missing-coverage stage lost its available observations'
        assert '覆盖不足' in unavailable['effect']
        ws.evaluate("document.querySelector('[data-tab=learning]').click();document.getElementById('learning-metric').value='roc_auc';document.getElementById('learning-metric').dispatchEvent(new Event('change'));true")
        learning = ws.evaluate("({traces:document.getElementById('learning-plot').data.length,rows:document.getElementById('learning-table').querySelectorAll('tbody tr').length})")
        assert learning['traces'] == 9 and learning['rows'] == 12
        # Exercise mobile viewport and restore desktop for the preview.
        ws.call('Emulation.setDeviceMetricsOverride', {'width': 390, 'height': 844, 'deviceScaleFactor': 1, 'mobile': False})
        ws.evaluate("window.dispatchEvent(new Event('resize'));true")
        time.sleep(.5)
        mobile = ws.evaluate("({viewport:innerWidth,pageWidth:document.documentElement.scrollWidth})")
        assert mobile['pageWidth'] <= mobile['viewport'] + 1, mobile
        ws.call('Emulation.setDeviceMetricsOverride', {'width': 1360, 'height': 1080, 'deviceScaleFactor': 1, 'mobile': False})
        ws.evaluate("document.querySelector('[data-tab=events]').click();document.getElementById('unit').value='C01';document.getElementById('unit').dispatchEvent(new Event('change'));document.getElementById('feature').value='log_rms_z';document.getElementById('feature').dispatchEvent(new Event('change'));true")
        time.sleep(.5)
        screenshot = ws.call('Page.captureScreenshot', {'format': 'png', 'captureBeyondViewport': False})
        (run / 'preview.png').write_bytes(base64.b64decode(screenshot['data']))
        errors = [event for event in ws.events if event.get('method') == 'Runtime.exceptionThrown']
        assert not errors, errors
        report = {'status': 'passed', 'initial': initial, 'interaction_checks': interactions,
                  'missing_coverage': unavailable, 'learning': learning, 'mobile': mobile,
                  'uncaught_browser_exceptions': len(errors)}
        (run / 'browser_check.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps({'status': 'passed', 'plot_count': initial['plots'], 'selector_checks': len(interactions),
                          'mobile': mobile, 'screenshot': str(run / 'preview.png')}, ensure_ascii=False))
    finally:
        if ws:
            try:
                ws.call('Browser.close')
            except Exception:
                pass
            ws.sock.close()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.terminate()


if __name__ == '__main__':
    main()
