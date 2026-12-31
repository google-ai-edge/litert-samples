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

from absl.testing import absltest
from absl.testing import parameterized

from models.openbmb.minicpm_o_5_5.examples.omni_client import tools


class ToolsTest(parameterized.TestCase):

  @parameterized.named_parameters(
      dict(testcase_name='addition', expression='2 + 3 * 4', expected=14.0),
      dict(testcase_name='unary_neg', expression='-10 / 4', expected=-2.5),
      dict(testcase_name='floor_div', expression='17 // 5', expected=3.0),
  )
  def test_safe_calculate_valid(self, expression: str, expected: float):
    self.assertAlmostEqual(expected, tools.safe_calculate(expression))

  @parameterized.named_parameters(
      dict(testcase_name='function_call', expression='__import__("os")'),
      dict(testcase_name='div_zero', expression='1 / 0'),
      dict(testcase_name='bool_literal', expression='True + 1'),
  )
  def test_safe_calculate_rejects_unsafe_or_invalid(self, expression: str):
    with self.assertRaisesRegex(ValueError, r'.+'):
      tools.safe_calculate(expression)


if __name__ == '__main__':
  absltest.main()
