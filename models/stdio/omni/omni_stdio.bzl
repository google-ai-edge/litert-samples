# Copyright 2026 Google LLC.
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

"""A program that keeps models of LiteRT Omni loaded for LiteRT CLI."""

load("@rules_cc//cc:cc_binary.bzl", "cc_binary")

def omni_stdio_binary(name, models, **kwargs):
    """Links models into a program that answers requests on stdin.

    Like `omni_runner_binary` of LiteRT-LM, but the model stays loaded. See
    omni_stdio.h.

    Args:
      name: Name of the program.
      models: The `cc_library` targets that register the models.
      **kwargs: For `cc_binary`.
    """
    cc_binary(
        name = name,
        additional_linker_inputs = select({
            "@platforms//os:windows": ["//models/stdio/omni:windows.manifest"],
            "//conditions:default": [],
        }),
        linkopts = select({
            "@platforms//os:windows": [
                "/MANIFEST:EMBED",
                "/MANIFESTINPUT:$(location //models/stdio/omni:windows.manifest)",
            ],
            "//conditions:default": [],
        }),
        deps = ["//models/stdio/omni:omni_stdio_main"] + models,
        **kwargs,
    )
