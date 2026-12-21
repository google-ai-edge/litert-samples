#!/usr/bin/env python3
# Copyright 2026 Ridlo Abelian. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Offline Islamic Neuro-Symbolic Assistant using Google LiteRT-LM (v0.21.0+).

Combines on-device LiteRT-LM function calling (Qwen3-0.6B.litertlm or gemma-4-E2B-it.litertlm)
with deterministic, zero-hallucination Islamic solvers for:
  - Exact rational Faraid (Islamic inheritance) calculation
  - Zakat Mal (85g gold nisab, 2.5% rate) obligation checking
  - Canonical 114-surah / 6,236-ayah Hafs Qur'an citation bounds verification (TakhrijGuard)
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction

# Canonical Hafs 'an 'Asim ayah counts for all 114 surahs (total: 6,236 ayahs)
HAFS_SURAH_AYAHS: tuple[int, ...] = (
    7, 286, 200, 176, 120, 165, 206, 75, 129, 109, 123, 111, 43, 52, 99, 128,
    111, 110, 98, 135, 112, 78, 118, 64, 77, 227, 93, 88, 69, 60, 34, 30, 73,
    54, 45, 83, 182, 88, 75, 85, 54, 53, 89, 59, 37, 35, 38, 29, 18, 45, 60,
    49, 62, 55, 78, 96, 29, 22, 24, 13, 14, 11, 11, 18, 12, 12, 30, 52, 52,
    44, 28, 28, 20, 56, 40, 31, 50, 40, 46, 42, 29, 19, 36, 25, 22, 17, 19,
    26, 30, 20, 15, 21, 11, 8, 8, 19, 5, 8, 8, 11, 11, 8, 3, 9, 5, 4, 7, 3,
    6, 3, 5, 4, 5, 6,
)


def _strip_gemma4_quotes(val: str) -> str:
    """Strip raw Gemma 4 quote tokens (<|\"|>) if present (LiteRT-LM Issue #2172)."""
    return val.replace('<|"|>', "").strip() if isinstance(val, str) else val

def _coerce_int(val: int | float | str) -> int:
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(val)
    cleaned = _strip_gemma4_quotes(str(val)).replace(",", "").replace("_", "").replace(".", "")
    return int(cleaned)


def _coerce_bool(val: bool | int | str) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    return _strip_gemma4_quotes(str(val)).lower() in ("true", "1", "yes", "ya")


def solve_faraid_inheritance(
    estate_idr: int,
    has_husband: bool = False,
    has_wife: bool = False,
    sons: int = 0,
    daughters: int = 0,
    has_father: bool = False,
    has_mother: bool = False,
) -> str:
    """Compute exact Islamic inheritance (Faraid) shares using exact rational fractions.

    Args:
      estate_idr: Net estate value in IDR after funeral costs, debts, and wasiyyah.
      has_husband: True if the deceased left a surviving husband.
      has_wife: True if the deceased left a surviving wife.
      sons: Number of surviving sons.
      daughters: Number of surviving daughters.
      has_father: True if the father survives.
      has_mother: True if the mother survives.
    """
    estate_idr = _coerce_int(estate_idr)
    has_husband = _coerce_bool(has_husband)
    has_wife = _coerce_bool(has_wife)
    sons = _coerce_int(sons)
    daughters = _coerce_int(daughters)
    has_father = _coerce_bool(has_father)
    has_mother = _coerce_bool(has_mother)
    if has_husband and has_wife:
        return json.dumps({"error": "Cannot have both surviving husband and wife."})
    has_children = (sons + daughters) > 0
    fixed: dict[str, Fraction] = {}
    if has_husband:
        fixed["husband"] = Fraction(1, 4) if has_children else Fraction(1, 2)
    if has_wife:
        fixed["wife"] = Fraction(1, 8) if has_children else Fraction(1, 4)
    if has_mother:
        fixed["mother"] = Fraction(1, 6) if has_children else Fraction(1, 3)
    if has_father and has_children:
        fixed["father"] = Fraction(1, 6)

    fixed_sum = sum(fixed.values(), Fraction(0, 1))
    rem = max(Fraction(0, 1), Fraction(1, 1) - fixed_sum)
    shares: dict[str, Fraction] = dict(fixed)
    awl_applied = False

    if sons > 0:
        units = 2 * sons + daughters
        shares["sons_total"] = rem * Fraction(2 * sons, units)
        if daughters > 0:
            shares["daughters_total"] = rem * Fraction(daughters, units)
    elif daughters > 0:
        shares["daughters_total"] = Fraction(1, 2) if daughters == 1 else Fraction(2, 3)
        total = sum(shares.values(), Fraction(0, 1))
        if total > 1:
            awl_applied = True
            shares = {k: v / total for k, v in shares.items()}
        elif total < 1 and has_father:
            shares["father"] = shares.get("father", Fraction(0, 1)) + (Fraction(1, 1) - total)
    elif has_father:
        shares["father"] = shares.get("father", Fraction(0, 1)) + rem

    return json.dumps({
        "estate_idr": estate_idr,
        "awl_applied": awl_applied,
        "shares_fraction": {k: str(v) for k, v in shares.items()},
        "shares_idr": {k: int(round(float(v) * estate_idr)) for k, v in shares.items()},
        "sum_check": str(sum(shares.values(), Fraction(0, 1))),
    })


def compute_zakat_mal(
    net_wealth_idr: int,
    gold_price_per_gram_idr: int = 1500000,
    haul_met: bool = True,
) -> str:
    """Compute Zakat Mal obligation based on the 85-gram gold nisab and 2.5 percent rate.

    Args:
      net_wealth_idr: Total zakatable net wealth in IDR.
      gold_price_per_gram_idr: Gold price per gram in IDR (default 1500000).
      haul_met: True if wealth has been held for one lunar year (haul).
    """
    net_wealth_idr = _coerce_int(net_wealth_idr)
    gold_price_per_gram_idr = _coerce_int(gold_price_per_gram_idr)
    haul_met = _coerce_bool(haul_met)
    nisab = 85 * gold_price_per_gram_idr
    obligatory = bool(haul_met and net_wealth_idr >= nisab)
    zakat_due = int(round(net_wealth_idr * 0.025)) if obligatory else 0
    return json.dumps({
        "nisab_idr": nisab,
        "net_wealth_idr": net_wealth_idr,
        "haul_met": haul_met,
        "zakat_obligatory": obligatory,
        "zakat_due_idr": zakat_due,
    })


def verify_quran_citation(surah_number: int, ayah_number: int) -> str:
    """Verify whether a Qur'an surah and ayah number exist within canonical Hafs bounds.

    Args:
      surah_number: Surah number from 1 to 114.
      ayah_number: Ayah number within the surah.
    """
    surah_number = _coerce_int(surah_number)
    ayah_number = _coerce_int(ayah_number)
    if surah_number < 1 or surah_number > 114:
        return json.dumps({
            "valid": False,
            "verdict": "INVALID_SURAH_BOUNDS",
            "reason": f"Surah {surah_number} is outside canonical range 1..114.",
        })
    max_ayah = HAFS_SURAH_AYAHS[surah_number - 1]
    valid = 1 <= ayah_number <= max_ayah
    return json.dumps({
        "valid": valid,
        "surah_number": surah_number,
        "ayah_number": ayah_number,
        "max_ayah": max_ayah,
        "verdict": "VALID_BOUNDS" if valid else "OUT_OF_BOUNDS",
    })


def run_litert_lm(model_path: str, prompt: str) -> str:
    import litert_lm

    with litert_lm.Engine(model_path, backend=litert_lm.Backend.CPU()) as engine:
        with engine.create_conversation(
            system_message=(
                "You are an offline Islamic Neuro-Symbolic assistant. "
                "Always call the deterministic tools for Faraid, Zakat Mal, and Qur'an citation bounds."
            ),
            tools=[
                litert_lm.tool_from_function(solve_faraid_inheritance),
                litert_lm.tool_from_function(compute_zakat_mal),
                litert_lm.tool_from_function(verify_quran_citation),
            ],
            automatic_tool_calling=True,
        ) as conv:
            reply = conv.send_message(_strip_gemma4_quotes(prompt))
            return reply.to_json() if hasattr(reply, "to_json") else str(reply)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Offline Islamic Neuro-Symbolic Assistant on LiteRT-LM")
    ap.add_argument("--model", required=True, help="Local path to Qwen3-0.6B.litertlm or gemma-4-E2B-it.litertlm")
    ap.add_argument("--prompt", required=True, help="User query in Indonesian, Arabic, or English")
    args = ap.parse_args()
    print(run_litert_lm(args.model, args.prompt))


if __name__ == "__main__":
    main()
