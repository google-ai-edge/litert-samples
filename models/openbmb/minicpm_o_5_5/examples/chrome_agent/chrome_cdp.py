# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Pure-stdlib Chrome DevTools Protocol (CDP) session and action safety helpers.

Controls a live Google Chrome browser via standard Chrome DevTools Protocol
(CDP) using Python's standard library only (no Playwright or third-party
WebSocket dependency). Used by `chrome_live_lib` to navigate, click, type,
scroll, evaluate DOM helpers, and capture viewport screenshots.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping
import contextlib
import dataclasses
import hashlib
import json
import os
import pathlib
import secrets
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from typing import Any
import urllib.parse
import urllib.request

Json = Any

_WS_GUID = '258EAFA5-E914-47DA-95CA-C5AB0DC85B11'
_DANGEROUS_HOTKEY_SETS: tuple[frozenset[str], ...] = (
    frozenset({'cmd', 'shift', 'delete'}),
    frozenset({'command', 'shift', 'delete'}),
    frozenset({'ctrl', 'shift', 'delete'}),
    frozenset({'control', 'shift', 'delete'}),
    frozenset({'cmd', 'shift', 'backspace'}),
    frozenset({'ctrl', 'shift', 'backspace'}),
    frozenset({'cmd', 'q'}),
    frozenset({'alt', 'f4'}),
)
_SNAP_TO_CONTROL_JS = """(x, y) => {
  const selector = 'a[href],button,input,textarea,select,summary,label,' +
      '[role=button],[role=link],[role=tab],[role=menuitem],[onclick]';
  const isHud = (e) => !!e.closest('[data-minicpm-hud]');
  const label = (e) => (e.getAttribute('aria-label') || e.innerText ||
      e.placeholder || e.value || e.title || e.tagName).trim();
  const hit = document.elementFromPoint(x, y);
  const on = hit && hit.closest(selector);
  if (on && !isHud(on)) return {x, y, label: label(on)};
  let best = null, bestDistance = 40;
  for (const e of document.querySelectorAll(selector)) {
    if (isHud(e)) continue;
    const r = e.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    const dx = Math.max(r.left - x, 0, x - r.right);
    const dy = Math.max(r.top - y, 0, y - r.bottom);
    const distance = Math.hypot(dx, dy);
    if (distance >= bestDistance) continue;
    const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const top = document.elementFromPoint(cx, cy);
    if (!top || !(e.contains(top) || top.contains(e))) continue;
    bestDistance = distance;
    best = {x: cx, y: cy, label: label(e)};
  }
  return best;
}"""
_CHROME_CANDIDATES: tuple[str, ...] = (
    '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    '/Applications/Chromium.app/Contents/MacOS/Chromium',
    '/usr/bin/google-chrome',
    '/usr/bin/chromium',
    '/usr/bin/chromium-browser',
)


@dataclasses.dataclass(frozen=True)
class BrowserAction:
  """One structured GUI browser action.

  Attributes:
    action_type: Action verb (`click`, `type`, `key`, `scroll`, `hotkey`,
      `done`).
    x: Viewport X coordinate in pixels (0..viewport_width).
    y: Viewport Y coordinate in pixels (0..viewport_height).
    text: Text payload for `type` actions.
    key: Single key name for `key` actions (for example, `Enter`).
    keys: Key chord sequence for `hotkey` actions.
    delta_y: Vertical scroll delta in pixels for `scroll` actions.
    reason: Short human-readable explanation of the action.
  """

  action_type: str
  x: float = 0.0
  y: float = 0.0
  text: str = ''
  key: str = ''
  keys: tuple[str, ...] = ()
  delta_y: float = 0.0
  reason: str = ''


@dataclasses.dataclass(frozen=True)
class SafetyDecision:
  """Safety gate verdict for a proposed browser action.

  Attributes:
    allowed: True if the action may be dispatched to Chrome automatically.
    reason: Human-readable explanation when blocked.
  """

  allowed: bool
  reason: str = ''


def check_action_safety(action: BrowserAction) -> SafetyDecision:
  """Evaluates whether `action` is safe for autonomous browser actuation."""
  if action.action_type == 'hotkey':
    normalized = frozenset(k.strip().lower() for k in action.keys if k.strip())
    for forbidden in _DANGEROUS_HOTKEY_SETS:
      if forbidden.issubset(normalized):
        chord = ' '.join(action.keys)
        return SafetyDecision(
            allowed=False,
            reason=f'CONFIRM REQUIRED: Destructive hotkey ({chord}) blocked.',
        )
  if action.action_type == 'type':
    lower_text = action.text.lower()
    if 'rm -rf' in lower_text or 'drop table' in lower_text:
      return SafetyDecision(
          allowed=False,
          reason='CONFIRM REQUIRED: Potentially destructive command blocked.',
      )
  return SafetyDecision(allowed=True)


def encode_ws_text_frame(payload: str, mask_key: bytes | None = None) -> bytes:
  """Encodes a client-masked RFC 6455 text WebSocket frame."""
  data = payload.encode('utf-8')
  key = mask_key if mask_key is not None else secrets.token_bytes(4)
  header = bytearray([0x81])  # FIN=1, opcode=0x1 (text)
  length = len(data)
  if length < 126:
    header.append(0x80 | length)
  elif length < 65536:
    header.append(0x80 | 126)
    header.extend(struct.pack('>H', length))
  else:
    header.append(0x80 | 127)
    header.extend(struct.pack('>Q', length))
  header.extend(key)
  masked = bytes(b ^ key[i % 4] for i, b in enumerate(data))
  return bytes(header) + masked


def decode_ws_frame_header(raw: bytes) -> tuple[int, int, int]:
  """Decodes a server-to-client RFC 6455 frame header.

  Args:
    raw: Byte prefix containing at least the full header.

  Returns:
    Tuple `(opcode, payload_len, header_bytes)`.
  """
  opcode = raw[0] & 0x0F
  length_byte = raw[1] & 0x7F
  if length_byte < 126:
    return opcode, length_byte, 2
  if length_byte == 126:
    return opcode, struct.unpack('>H', raw[2:4])[0], 4
  return opcode, struct.unpack('>Q', raw[2:10])[0], 10


class MinimalWebSocketClient:
  """Zero-dependency RFC 6455 WebSocket client for localhost Chrome CDP."""

  def __init__(self, ws_url: str, timeout_sec: float = 30.0):
    """Connects and completes the HTTP/1.1 WebSocket upgrade handshake."""
    parsed = urllib.parse.urlparse(ws_url)
    host = parsed.hostname or '127.0.0.1'
    port = parsed.port or 80
    path = parsed.path or '/'
    if parsed.query:
      path = f'{path}?{parsed.query}'

    self._sock = socket.create_connection((host, port), timeout=timeout_sec)
    self._buf = bytearray()
    sec_key = base64.b64encode(secrets.token_bytes(16)).decode('ascii')
    handshake = (
        f'GET {path} HTTP/1.1\r\n'
        f'Host: {host}:{port}\r\n'
        'Upgrade: websocket\r\n'
        'Connection: Upgrade\r\n'
        f'Sec-WebSocket-Key: {sec_key}\r\n'
        'Sec-WebSocket-Version: 13\r\n\r\n'
    )
    self._sock.sendall(handshake.encode('ascii'))
    raw_resp = self._recv_until(b'\r\n\r\n')
    expected_accept = base64.b64encode(
        hashlib.sha1((sec_key + _WS_GUID).encode('ascii')).digest()
    ).decode('ascii')
    if (
        b'101 ' not in raw_resp
        or expected_accept.encode('ascii') not in raw_resp
    ):
      self.close()
      raise RuntimeError(f'WebSocket upgrade failed: {raw_resp[:200]!r}')

  def _recv_exact(self, num_bytes: int) -> bytes:
    """Reads exactly `num_bytes` from the socket buffer."""
    while len(self._buf) < num_bytes:
      chunk = self._sock.recv(65536)
      if not chunk:
        raise RuntimeError('WebSocket connection closed unexpectedly.')
      self._buf.extend(chunk)
    out = bytes(self._buf[:num_bytes])
    del self._buf[:num_bytes]
    return out

  def _recv_until(self, delimiter: bytes) -> bytes:
    """Reads from the socket until `delimiter` is observed."""
    while True:
      idx = self._buf.find(delimiter)
      if idx != -1:
        end = idx + len(delimiter)
        out = bytes(self._buf[:end])
        del self._buf[:end]
        return out
      chunk = self._sock.recv(4096)
      if not chunk:
        raise RuntimeError('Connection closed during WebSocket handshake.')
      self._buf.extend(chunk)

  def send_text(self, text: str) -> None:
    """Sends one UTF-8 text frame to the server."""
    self._sock.sendall(encode_ws_text_frame(text))

  def recv_text(self) -> str:
    """Receives the next complete text message (handling pings/fragments)."""
    fragments: list[bytes] = []
    while True:
      first_two = self._recv_exact(2)
      fin = bool(first_two[0] & 0x80)
      opcode = first_two[0] & 0x0F
      masked = bool(first_two[1] & 0x80)
      length_code = first_two[1] & 0x7F
      if length_code == 126:
        payload_len = struct.unpack('>H', self._recv_exact(2))[0]
      elif length_code == 127:
        payload_len = struct.unpack('>Q', self._recv_exact(8))[0]
      else:
        payload_len = length_code
      mask_key = self._recv_exact(4) if masked else b''
      payload = self._recv_exact(payload_len)
      if masked:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))

      if opcode == 0x9:  # Ping -> reply Pong
        pong_hdr = (
            bytes([0x8A, 0x80 | min(len(payload), 125)]) + b'\x00\x00\x00\x00'
        )
        self._sock.sendall(pong_hdr + payload[:125])
        continue
      if opcode == 0x8:  # Close
        raise RuntimeError('WebSocket closed by Chrome.')
      if opcode in (0x1, 0x0):
        fragments.append(payload)
        if fin:
          return b''.join(fragments).decode('utf-8')

  def close(self) -> None:
    """Closes the underlying TCP socket."""
    try:
      self._sock.close()
    except OSError:
      pass


def _windows_chrome_candidates() -> tuple[str, ...]:
  """Returns common Google Chrome / Chromium paths on Windows."""
  candidates: list[str] = []
  for env_var in ('PROGRAMFILES', 'PROGRAMFILES(X86)', 'LOCALAPPDATA'):
    base = os.environ.get(env_var, '')
    if not base:
      continue
    candidates.append(
        os.path.join(base, 'Google', 'Chrome', 'Application', 'chrome.exe')
    )
    candidates.append(
        os.path.join(base, 'Chromium', 'Application', 'chrome.exe')
    )
  return tuple(candidates)


def find_chrome_binary(explicit_path: str = '') -> str:
  """Locates a local Google Chrome or Chromium executable."""
  if explicit_path:
    return explicit_path
  for candidate in (*_CHROME_CANDIDATES, *_windows_chrome_candidates()):
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
      return candidate
  for name in ('google-chrome', 'chromium', 'chromium-browser', 'chrome'):
    found = shutil.which(name)
    if found:
      return found
  raise FileNotFoundError(
      'Google Chrome not found; pass --chrome_binary=/path/to/chrome.'
  )


# Wider screenshots take the model longer to read. Narrower ones make the text
# of a maximized window too small for it to find links reliably.
_MAX_SCREENSHOT_WIDTH = 1600

# Enlarges pages in windows wider than 1280 pixels, so that text stays readable
# in the scaled down screenshot. CSS zoom keeps the layout for the full window
# width, while the zoom of Chrome can make a site hide its search box.
_ENLARGE_PAGE_IN_LARGE_WINDOW_JS = """(() => {
  if (window !== window.top) return;  // Frames grow with the page.
  const update = () => {
    const root = document.documentElement;
    if (root) {
      root.style.zoom = Math.min(1.5, Math.max(1, innerWidth / 1280));
    }
  };
  update();
  document.addEventListener('DOMContentLoaded', update);
  addEventListener('resize', update);
})()"""


class ChromeCdpSession:
  """Controls a real Google Chrome browser over localhost CDP."""

  def __init__(
      self,
      *,
      cdp_url: str = '',
      chrome_binary: str = '',
      viewport_width: int = 1280,
      viewport_height: int = 720,
      headless: bool = True,
      start_url: str = 'about:blank',
      debug_port: int = 19222,
      disable_sandbox: bool = False,
      follow_window: bool = False,
  ):
    """Starts Chrome (if `cdp_url` is empty) and attaches to the active tab.

    Args:
      cdp_url: URL of a running Chrome to attach to. Empty starts a new one.
      chrome_binary: Path to Chrome. Empty searches the usual locations.
      viewport_width: Page width, or initial window width with `follow_window`.
      viewport_height: Page height, or initial window height with
        `follow_window`.
      headless: Whether to start Chrome without a window.
      start_url: Page to open when starting Chrome.
      debug_port: Debugging port of the started Chrome.
      disable_sandbox: Whether to start Chrome without its sandbox.
      follow_window: Whether the page fills the window as the user resizes it,
        instead of keeping a fixed size. Large windows also enlarge the page.
    """
    self._follow_window = follow_window
    self._viewport_width = viewport_width
    self._viewport_height = viewport_height
    self._proc: subprocess.Popen[bytes] | None = None
    self._profile_dir: pathlib.Path | None = None
    self._ws: MinimalWebSocketClient | None = None
    self._cdp_lock = threading.Lock()
    self._msg_id = 0

    try:
      if not cdp_url:
        chrome_path = find_chrome_binary(chrome_binary)
        self._profile_dir = pathlib.Path(
            tempfile.mkdtemp(prefix='minicpm_chrome_prof_')
        )
        cmd = [
            chrome_path,
            f'--remote-debugging-port={debug_port}',
            f'--user-data-dir={self._profile_dir}',
            '--no-first-run',
            '--no-default-browser-check',
            f'--window-size={viewport_width},{viewport_height}',
        ]
        if disable_sandbox:
          cmd.extend(['--disable-gpu-sandbox', '--no-sandbox'])
        if headless:
          cmd.append('--headless=new')
        cmd.append(start_url)
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        cdp_url = f'http://127.0.0.1:{debug_port}'

      ws_url = self._wait_for_page_ws(cdp_url)
      self._ws = MinimalWebSocketClient(ws_url)
      self._cdp('Page.enable')
      self._cdp('Runtime.enable')
      if follow_window:
        self._cdp(
            'Page.addScriptToEvaluateOnNewDocument',
            {'source': _ENLARGE_PAGE_IN_LARGE_WINDOW_JS},
        )
        # Fails if the start page is loading, which then runs the script itself.
        with contextlib.suppress(RuntimeError):
          self.evaluate(_ENLARGE_PAGE_IN_LARGE_WINDOW_JS)
      else:
        self._cdp(
            'Emulation.setDeviceMetricsOverride',
            {
                'width': viewport_width,
                'height': viewport_height,
                'deviceScaleFactor': 1,
                'mobile': False,
            },
        )
    except Exception:
      self.close()
      raise

  def _wait_for_page_ws(self, cdp_url: str, timeout_sec: float = 20.0) -> str:
    """Polls Chrome's `/json/list` endpoint for an attachable page target."""
    deadline = time.monotonic() + timeout_sec
    list_url = cdp_url.rstrip('/') + '/json/list'
    while time.monotonic() < deadline:
      try:
        with urllib.request.urlopen(list_url, timeout=2.0) as resp:
          targets = json.loads(resp.read().decode('utf-8'))
        for target in targets:
          if (
              isinstance(target, dict)
              and target.get('type') == 'page'
              and target.get('webSocketDebuggerUrl')
          ):
            return str(target['webSocketDebuggerUrl'])
      except (OSError, ValueError):
        pass
      time.sleep(0.25)
    raise RuntimeError(f'Timed out waiting for Chrome CDP at {list_url}')

  def _cdp(
      self, method: str, params: Mapping[str, Json] | None = None
  ) -> Mapping[str, Json]:
    """Sends one CDP JSON-RPC command and waits for its matching response."""
    with self._cdp_lock:
      self._msg_id += 1
      target_id = self._msg_id
      req: dict[str, Json] = {'id': target_id, 'method': method}
      if params:
        req['params'] = dict(params)
      ws = self._ws
      if ws is None:
        raise RuntimeError('Chrome CDP session is closed.')
      ws.send_text(json.dumps(req))
      while True:
        msg = json.loads(ws.recv_text())
        if msg.get('id') == target_id:
          if 'error' in msg:
            raise RuntimeError(f'CDP {method} failed: {msg["error"]}')
          return msg.get('result') or {}

  def navigate(self, url: str) -> None:
    """Navigates Chrome to `url` and waits briefly for initial paint."""
    self._cdp('Page.navigate', {'url': url})
    self.wait_until_loaded()

  def wait_until_loaded(self, timeout_sec: float = 8.0) -> None:
    """Waits until the page has loaded, or until the timeout."""
    deadline = time.monotonic() + timeout_sec
    time.sleep(0.4)  # Lets a navigation start before its state is checked.
    while time.monotonic() < deadline:
      try:
        state = self.evaluate('document.readyState')
      except RuntimeError:
        state = ''  # The page is being replaced.
      if state == 'complete':
        break
      time.sleep(0.1)
    time.sleep(0.2)

  def evaluate(self, expression: str) -> Json:
    """Returns the JSON value of a JavaScript expression in the page."""
    res = self._cdp(
        'Runtime.evaluate', {'expression': expression, 'returnByValue': True}
    )
    result = res.get('result')
    return result.get('value') if isinstance(result, dict) else None

  def snap_to_control(self, x: float, y: float) -> tuple[float, float, str]:
    """Moves a predicted click onto the control it most likely targets.

    Predicted points can miss a small link by a few pixels. If the point is not
    on a control, the nearest one within 40 pixels is used.

    Args:
      x: Predicted viewport X coordinate.
      y: Predicted viewport Y coordinate.

    Returns:
      The click point and the label of the control, which is empty if none is
      close enough.
    """
    found = self.evaluate(
        '(' + _SNAP_TO_CONTROL_JS + f')({float(x)}, {float(y)})'
    )
    if not isinstance(found, dict):
      return x, y, ''
    return float(found['x']), float(found['y']), str(found['label'])

  def current_url(self) -> str:
    """Returns `window.location.href` from the live page."""
    res = self._cdp(
        'Runtime.evaluate',
        {'expression': 'window.location.href', 'returnByValue': True},
    )
    return str((res.get('result') or {}).get('value') or '')

  def _visual_viewport(self) -> tuple[Mapping[str, Json], float]:
    """Returns the visible page in CSS pixels, and its width in screen pixels."""
    metrics = self._cdp('Page.getLayoutMetrics')
    viewport = metrics.get('cssVisualViewport')
    screen_viewport = metrics.get('visualViewport')
    if not isinstance(viewport, dict) or not isinstance(screen_viewport, dict):
      raise RuntimeError('Chrome did not report the page size.')
    return viewport, float(screen_viewport['clientWidth'])

  def viewport_size(self) -> tuple[float, float]:
    """Returns the current width and height of the visible page."""
    viewport, _ = self._visual_viewport()
    return float(viewport['clientWidth']), float(viewport['clientHeight'])

  def capture_screenshot(self, dest_path: pathlib.Path) -> pathlib.Path:
    """Captures the live Chrome viewport as PNG.

    With `follow_window`, large pages are scaled down, so a large or
    high-density window does not slow the model down.

    Args:
      dest_path: Path of the PNG file to write.

    Returns:
      `dest_path`.
    """
    params: dict[str, Json] = {'format': 'png'}
    if self._follow_window:
      viewport, screen_width = self._visual_viewport()
      # Page sizes are in zoomed pixels, but the clip is in unzoomed ones.
      zoom = float(viewport.get('zoom') or 1.0)
      params['clip'] = {
          'x': float(viewport['pageX']) * zoom,
          'y': float(viewport['pageY']) * zoom,
          'width': float(viewport['clientWidth']) * zoom,
          'height': float(viewport['clientHeight']) * zoom,
          'scale': min(1.0, _MAX_SCREENSHOT_WIDTH / max(1.0, screen_width)),
      }
    res = self._cdp('Page.captureScreenshot', params)
    raw_png = base64.b64decode(str(res['data']))
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(raw_png)
    return dest_path

  def click(self, x: float, y: float) -> None:
    """Dispatches real mouse move + press + release at `(x, y)`."""
    self._cdp(
        'Input.dispatchMouseEvent', {'type': 'mouseMoved', 'x': x, 'y': y}
    )
    self._cdp(
        'Input.dispatchMouseEvent',
        {
            'type': 'mousePressed',
            'x': x,
            'y': y,
            'button': 'left',
            'clickCount': 1,
        },
    )
    self._cdp(
        'Input.dispatchMouseEvent',
        {
            'type': 'mouseReleased',
            'x': x,
            'y': y,
            'button': 'left',
            'clickCount': 1,
        },
    )
    time.sleep(0.4)

  def type_text(self, text: str) -> None:
    """Inserts `text` into the active focused input element."""
    self._cdp('Input.insertText', {'text': text})
    time.sleep(0.3)

  def press_key(self, key: str) -> None:
    """Dispatches a keyDown + keyUp pair (defaults to Enter key mapping)."""
    is_enter = key.lower() in ('enter', 'return')
    params: dict[str, Json] = {
        'key': 'Enter' if is_enter else key,
        'code': 'Enter' if is_enter else key,
    }
    if is_enter:
      params['windowsVirtualKeyCode'] = 13
      params['text'] = '\r'
    self._cdp('Input.dispatchKeyEvent', {'type': 'keyDown', **params})
    self._cdp('Input.dispatchKeyEvent', {'type': 'keyUp', **params})
    if is_enter:
      self.wait_until_loaded()
    else:
      time.sleep(0.2)

  def scroll(self, x: float, y: float, delta_y: float) -> None:
    """Dispatches a real wheel scroll event on the page."""
    self._cdp(
        'Input.dispatchMouseEvent',
        {
            'type': 'mouseWheel',
            'x': x,
            'y': y,
            'deltaX': 0,
            'deltaY': delta_y,
        },
    )
    time.sleep(0.6)

  def close(self) -> None:
    """Closes the WebSocket and terminates any launched Chrome process."""
    if self._ws is not None:
      self._ws.close()
      self._ws = None
    if self._proc is not None:
      self._proc.terminate()
      try:
        self._proc.wait(timeout=5)
      except subprocess.TimeoutExpired:
        self._proc.kill()
      self._proc = None
    if self._profile_dir is not None:
      shutil.rmtree(self._profile_dir, ignore_errors=True)
      self._profile_dir = None
