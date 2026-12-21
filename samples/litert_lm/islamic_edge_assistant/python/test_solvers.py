#!/usr/bin/env python3
# Copyright 2026 Ridlo Abelian. All Rights Reserved.
# Licensed under the Apache License, Version 2.0
import json
import unittest

from islamic_neurosymbolic_litert_lm import (
    HAFS_SURAH_AYAHS,
    compute_zakat_mal,
    solve_faraid_inheritance,
    verify_quran_citation,
)


class TestIslamicSolvers(unittest.TestCase):
    def test_hafs_total_6236(self) -> None:
        self.assertEqual(len(HAFS_SURAH_AYAHS), 114)
        self.assertEqual(sum(HAFS_SURAH_AYAHS), 6236)

    def test_faraid_wife_son_daughter(self) -> None:
        res = json.loads(solve_faraid_inheritance(240_000_000, has_wife=True, sons=1, daughters=1))
        self.assertEqual(res["shares_fraction"]["wife"], "1/8")
        self.assertEqual(res["shares_fraction"]["sons_total"], "7/12")
        self.assertEqual(res["shares_fraction"]["daughters_total"], "7/24")
        self.assertEqual(res["sum_check"], "1")
        self.assertEqual(res["shares_idr"]["wife"], 30_000_000)

    def test_faraid_awl(self) -> None:
        res = json.loads(solve_faraid_inheritance(150_000_000, has_husband=True, daughters=2, has_father=True, has_mother=True))
        self.assertTrue(res["awl_applied"])
        self.assertEqual(res["sum_check"], "1")

    def test_zakat_mal(self) -> None:
        above = json.loads(compute_zakat_mal(200_000_000, gold_price_per_gram_idr=1_500_000, haul_met=True))
        self.assertTrue(above["zakat_obligatory"])
        self.assertEqual(above["zakat_due_idr"], 5_000_000)
        below = json.loads(compute_zakat_mal(50_000_000, gold_price_per_gram_idr=1_500_000, haul_met=True))
        self.assertFalse(below["zakat_obligatory"])
        self.assertEqual(below["zakat_due_idr"], 0)

    def test_takhrij_bounds(self) -> None:
        ok = json.loads(verify_quran_citation(2, 255))
        self.assertTrue(ok["valid"])
        bad = json.loads(verify_quran_citation(2, 300))
        self.assertFalse(bad["valid"])
        self.assertEqual(bad["verdict"], "OUT_OF_BOUNDS")


    def test_stringified_tool_args_from_slm(self) -> None:
        res = json.loads(solve_faraid_inheritance('<|"|>240000000<|"|>', has_wife="true", sons="1", daughters="1"))
        self.assertEqual(res["shares_fraction"]["wife"], "1/8")
        self.assertEqual(res["shares_idr"]["wife"], 30_000_000)

if __name__ == "__main__":
    unittest.main()
