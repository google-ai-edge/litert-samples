# Copyright 2026 The LiteRT Torch Authors.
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
# ==============================================================================
"""CLI entrypoint for exporting `nvidia/nemotron-3.5-asr-streaming-0.6b`."""

import fire

from models.nemotron.nemotron_3_5_asr_streaming.export import extension as nemotron_ext


def main(_=None):
  fire.Fire(nemotron_ext.export)


if __name__ == '__main__':
  main()
