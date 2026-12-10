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
"""CLI entrypoint for exporting Voxtral-Mini-4B-Realtime-2602 to LiteRT-LM."""

import fire

from models.voxtral.voxtral_mini_4b_realtime.export import extension as _  # pylint: disable=unused-import
from models.voxtral.voxtral_mini_4b_realtime.export import voxtral_mini_4b_realtime as voxtral_lib


def main(_=None) -> None:
  fire.Fire(voxtral_lib.export_voxtral_realtime)


if __name__ == "__main__":
  if hasattr(fire, "run"):
    main()
  else:
    main()
