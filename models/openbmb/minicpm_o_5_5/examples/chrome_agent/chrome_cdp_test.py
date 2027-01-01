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

from __future__ import annotations

import base64
import io
import json
import os
import pathlib
import threading
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized

from models.openbmb.minicpm_o_5_5.examples.chrome_agent import chrome_cdp


class _FakeChromeSocket:
  """Answers DevTools commands like a Chrome page scrolled down by 600."""

  def __init__(
      self, *, width: int, device_pixel_ratio: float = 1.0, zoom: float = 1.0
  ):
    self.commands: dict[str, Any] = {}
    self.reports_page_size = True
    self._width = width
    self._device_pixel_ratio = device_pixel_ratio
    self._zoom = zoom
    self._reply = ''

  def send_text(self, text: str) -> None:
    command = json.loads(text)
    self.commands[command['method']] = command.get('params')
    results = {
        'Page.getLayoutMetrics': {
            'cssVisualViewport': {
                'pageX': 0,
                'pageY': 600,
                'clientWidth': self._width,
                'clientHeight': 1000,
                'zoom': self._zoom,
            },
            'visualViewport': {
                'clientWidth': self._width * self._device_pixel_ratio
            },
        },
        'Page.captureScreenshot': {
            'data': base64.b64encode(b'png').decode('ascii')
        },
    }
    if not self.reports_page_size:
      del results['Page.getLayoutMetrics']
    self._reply = json.dumps(
        {'id': command['id'], 'result': results.get(command['method'], {})}
    )

  def recv_text(self) -> str:
    return self._reply

  def close(self) -> None:
    pass


class ChromeCdpSessionTest(parameterized.TestCase):

  def _session(self, socket, **kwargs):
    targets = [{'type': 'page', 'webSocketDebuggerUrl': 'ws://chrome/page'}]
    self.enter_context(
        mock.patch.object(
            chrome_cdp.urllib.request,
            'urlopen',
            return_value=io.BytesIO(json.dumps(targets).encode('utf-8')),
        )
    )
    self.enter_context(
        mock.patch.object(
            chrome_cdp, 'MinimalWebSocketClient', return_value=socket
        )
    )
    return chrome_cdp.ChromeCdpSession(cdp_url='http://chrome', **kwargs)

  @parameterized.named_parameters(
      ('small_window', 1000, 1.0, 1.0, 1.0),
      ('large_window', 3200, 1.0, 1.0, 0.5),
      ('large_high_density_window', 3200, 2.0, 1.0, 0.25),
      ('large_zoomed_window', 1600, 2.0, 2.0, 0.5),
  )
  def test_follow_window_scales_down_large_pages(
      self, width, device_pixel_ratio, zoom, scale
  ):
    socket = _FakeChromeSocket(
        width=width, device_pixel_ratio=device_pixel_ratio, zoom=zoom
    )
    session = self._session(socket, follow_window=True)
    path = pathlib.Path(self.create_tempdir().full_path) / 'page.png'

    session.capture_screenshot(path)

    self.assertEqual(path.read_bytes(), b'png')
    self.assertEqual(session.viewport_size(), (width, 1000))
    self.assertNotIn('Emulation.setDeviceMetricsOverride', socket.commands)
    self.assertIn(
        'style.zoom',
        socket.commands['Page.addScriptToEvaluateOnNewDocument']['source'],
    )
    self.assertEqual(
        socket.commands['Page.captureScreenshot']['clip'],
        {
            'x': 0,
            'y': 600 * zoom,
            'width': width * zoom,
            'height': 1000 * zoom,
            'scale': scale,
        },
    )

  def test_reports_missing_page_size(self):
    socket = _FakeChromeSocket(width=1280)
    session = self._session(socket, follow_window=True)
    socket.reports_page_size = False

    with self.assertRaisesRegex(RuntimeError, 'did not report the page size'):
      session.viewport_size()

  def test_page_has_a_fixed_size_by_default(self):
    socket = _FakeChromeSocket(width=1280)

    self._session(socket)

    override = socket.commands['Emulation.setDeviceMetricsOverride']
    self.assertEqual((override['width'], override['height']), (1280, 720))
    self.assertNotIn('Page.addScriptToEvaluateOnNewDocument', socket.commands)


class ChromeOmniLibTest(absltest.TestCase):

  def test_safety_gate_blocks_destructive_hotkey_and_command(self):
    bad_hotkey = chrome_cdp.BrowserAction(
        action_type='hotkey', keys=('cmd', 'shift', 'delete')
    )
    verdict = chrome_cdp.check_action_safety(bad_hotkey)
    self.assertFalse(verdict.allowed)
    self.assertIn('CONFIRM REQUIRED', verdict.reason)

    bad_type = chrome_cdp.BrowserAction(action_type='type', text='rm -rf /')
    self.assertFalse(chrome_cdp.check_action_safety(bad_type).allowed)

    safe = chrome_cdp.BrowserAction(action_type='click', x=100, y=50)
    self.assertTrue(chrome_cdp.check_action_safety(safe).allowed)

  def test_find_chrome_binary_checks_windows_program_files(self):
    tmp_dir = pathlib.Path(self.create_tempdir().full_path)
    fake_chrome = tmp_dir / 'Google' / 'Chrome' / 'Application' / 'chrome.exe'
    fake_chrome.parent.mkdir(parents=True)
    fake_chrome.write_bytes(b'MZ')
    fake_chrome.chmod(0o755)

    self.enter_context(mock.patch.object(chrome_cdp, '_CHROME_CANDIDATES', ()))
    self.enter_context(
        mock.patch.dict(
            os.environ,
            {
                'PROGRAMFILES': str(tmp_dir),
                'PROGRAMFILES(X86)': '',
                'LOCALAPPDATA': '',
            },
            clear=False,
        )
    )
    self.assertEqual(chrome_cdp.find_chrome_binary(), str(fake_chrome))

  def test_websocket_frame_encode_and_decode_header(self):
    frame = chrome_cdp.encode_ws_text_frame(
        'hello', mask_key=b'\x01\x02\x03\x04'
    )
    self.assertEqual(0x81, frame[0])
    self.assertEqual(0x85, frame[1])
    opcode, payload_len, header_len = chrome_cdp.decode_ws_frame_header(
        bytes([0x81, 0x05])
    )
    self.assertEqual(0x1, opcode)
    self.assertEqual(5, payload_len)
    self.assertEqual(2, header_len)

  def test_snap_to_control_js_excludes_hud_elements(self):
    self.assertIn('[data-minicpm-hud]', chrome_cdp._SNAP_TO_CONTROL_JS)

  def test_cdp_serializes_concurrent_calls(self):
    session = object.__new__(chrome_cdp.ChromeCdpSession)
    session._cdp_lock = threading.Lock()
    session._msg_id = 0
    active = [0]
    max_active = [0]
    lock = threading.Lock()

    class _FakeWs(chrome_cdp.MinimalWebSocketClient):

      def __init__(self):
        self._last_id = 0

      def send_text(self, text: str) -> None:
        with lock:
          active[0] += 1
          max_active[0] = max(max_active[0], active[0])
        self._last_id = json.loads(text)['id']
        threading.Event().wait(0.02)

      def recv_text(self) -> str:
        msg_id = self._last_id
        with lock:
          active[0] -= 1
        return json.dumps({'id': msg_id, 'result': {'ok': msg_id}})

    session._ws = _FakeWs()
    results: list[int] = []

    def _call() -> None:
      res = session._cdp('Runtime.evaluate', {'expression': '1'})
      results.append(int(res['ok']))

    threads = [threading.Thread(target=_call) for _ in range(4)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=5)
    self.assertEqual(max_active[0], 1)
    self.assertCountEqual(results, [1, 2, 3, 4])


if __name__ == '__main__':
  absltest.main()
