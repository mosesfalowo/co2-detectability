r"""LaTeX macros for the numbers of the background-draw replication.

Writes one \newcommand per number quoted in the proposed journal text and
the decomposition paragraph, so the text can \input the file and take its
numbers from the replication the way the manuscript takes its numbers from
manuscript/src-tex/numbers.tex (scripts/build_numbers.py). Each macro is a
leaf of background_replicates/summary/numbers.json, rounded to the
precision the text quotes it at; MACROS below is that list (numbers.json
path, decimals or None for an exact integer, claim ID).

Macro names are \nBg followed by the numbers.json path in CamelCase with
digits spelled out (LaTeX macro names take letters only), e.g.
f_drop_iid_m/median -> \nBgFDropIidMMedian. When one path is quoted at
two precisions, the later MACROS entry gets a suffix such as OneDp. A '%'
in a path stands for a '/' inside a numbers.json key (matched%60 is the
key "matched/60").

Inputs: the numbers dict built by summarize.py (numbers.json).
Outputs: background_replicates/summary/numbers_background.tex.

Run:  written by summarize.py; nothing to run on its own
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

# (numbers.json path below "numbers", decimals | None, claim ID)
MACROS = [
    ('n_rep0', None, 'M19'),
    ('n_iid', None, 'M19'),
    ('n_cnn_ensembles', None, 'M19'),
    ('n_cnn_earths', None, 'M19'),
    ('band_ratio_energy_by_f/15/max', 0, 'M-L380'),
    ('band_ratio_energy_by_f/30/min', 2, 'M-L380'),
    ('band_ratio_energy_by_f/30/max', 2, 'M-L380'),
    ('band_ratio_energy_by_f/45/min', 2, 'M-L380'),
    ('band_ratio_energy_by_f/45/max', 2, 'M-L380'),
    ('band_ratio_energy_by_f/15/min', 1, 'M19'),
    ('band_ratio_energy_by_f/15/max', 1, 'M19'),
    ('n_all', None, 'D-L132'),
    ('orderings_all_realizations/threshold_15_30_45_nrms60/k', None, 'D-L132'),
    ('orderings_all_realizations/exceedances_rise_with_f/k', None, 'D-L132'),
    ('orderings_all_realizations/matched_keeps_auc_15hz_nrms60/k', None, 'D-L132'),
    ('orderings_all_realizations/matched_loses_auc_45hz_nrms60/k', None, 'D-L132'),
    ('f_drop_iid_m/median', 1, 'D-L132'),
    ('f_drop_iid_m/p10', 1, 'D-L132'),
    ('f_drop_iid_m/p90', 1, 'D-L132'),
    ('f_drop_published_m', 1, 'D-L132'),
    ('f_drop50_published_m', 1, 'D-L132'),
    ('f_drop50_published_pct_iid', 0, 'D-L132'),
    ('anova_h_energy_f15_n60/sd_earth', 1, 'D-L132'),
    ('anova_h_energy_f30_n60/sd_earth', 1, 'D-L132'),
    ('anova_h_energy_f45_n60/sd_earth', 1, 'D-L132'),
    ('mdiff_f30_n60_positive/k', None, 'D-L132'),
    ('R05_sign_pattern_rep0/k', None, 'R05'),
    ('R05_sign_pattern_iid/k', None, 'R05'),
    ('R37_overshoot_at_45_60/rep0/k', None, 'R37'),
    ('R37_overshoot_at_45_60/iid/k', None, 'R37'),
    ('R37_overshoot_at_30_60/rep0/k', None, 'R37'),
    ('R37_overshoot_at_30_60/iid/k', None, 'R37'),
    ('R05_15_below_30_at_nominal60/k', None, 'R05'),
    ('R76_dropback60/median', 0, 'R76'),
    ('R76_dropback60/at_least_one/k', None, 'R76'),
    ('R08_monotone_30hz_rep0/energy/k', None, 'R08'),
    ('R13_max_seed_sd_30hz_m/n', None, 'R13'),
    ('R13_max_seed_sd_30hz_m/min', 2, 'R13'),
    ('R13_max_seed_sd_30hz_m/max', 2, 'R13'),
    ('R25_fulltest_max_shift_m/median', 2, 'R25'),
    ('R25_fulltest_max_shift_m/max', 1, 'R25'),
    ('R25_max_shift_location/matched%60', None, 'R25'),
    ('R25_some_shift_outside_band/k', None, 'R25'),
    ('R16_generic_highest_every_nrms/k', None, 'R16'),
    ('R16_ratio_over_matched/min', 1, 'R16'),
    ('R16_ratio_over_matched/max', 0, 'R16'),
    ('R16_ratio_over_energy/min', 1, 'R16'),
    ('R16_ratio_over_energy/max', 0, 'R16'),
    ('R57_background_half_at_floor/k', None, 'R57'),
    ('R57_d_bg05_30_m/median', 2, 'R57'),
    ('A04_h_matched_50_m/rep0/median', 1, 'A04'),
    ('A04_h_energy_50_m/iid/median', 1, 'A04'),
    ('R10_order/k', None, 'R10'),
    ('R10_iid_medians_m/15', 1, 'R10'),
    ('R10_iid_medians_m/30', 1, 'R10'),
    ('R10_iid_medians_m/45', 1, 'R10'),
    ('R10_h15_range_all_m/min', 1, 'R10'),
    ('R10_h15_range_all_m/max', 1, 'R10'),
    ('R11_raise_at_60/k', None, 'R11'),
    ('R11_largest_at_60/k', None, 'R11'),
    ('R39_matched_30_60_iid_m/median', 1, 'R39'),
    ('R39_matched_30_60_iid_m/p10', 1, 'R39'),
    ('R39_matched_30_60_iid_m/p90', 1, 'R39'),
    ('R39_generic_30_60_iid_m/median', 1, 'R39'),
    ('R41_three_way_order_cnn/k', None, 'R41'),
    ('R41_three_way_order_cnn/ties', None, 'R41'),
    ('R41_matched_below_energy/k', None, 'R41'),
    ('R14_45hz_lost/k', None, 'R14'),
    ('R14_15hz_kept/k', None, 'R14'),
    ('R14_30hz_lost_by_count/k', None, 'R14'),
    ('R47_iid_exceedance_medians/15', 0, 'R47'),
    ('R47_iid_exceedance_medians/30', 1, 'R47'),
    ('R47_iid_exceedance_medians/45', 0, 'R47'),
    ('R47_order/k', None, 'R47'),
    ('R78_cnn_lower_45/k', None, 'R78'),
    ('R78_matched_lower_15/k', None, 'R78'),
    ('R78_tie_15', None, 'R78'),
    ('R28_d_generic_60_m/median', 1, 'R28'),
    ('R28_d_voigt_60_m/median', 1, 'R28'),
    ('R60_matched_reversal/k', None, 'R60'),
    ('D05_fgain_gt_repgain/k', None, 'D05'),
    ('D05_cnn/k', None, 'D05'),
    ('D16_cnn/k', None, 'D16'),
    ('D16_margin_m/min', 2, 'D16'),
    ('R21_anchor_factor_max/max', 1, 'R21'),
    ('anova_h_energy_f15_n60/sd_earth', 2, 'decomp'),
    ('anova_h_energy_f15_n60/sd_inter', 2, 'decomp'),
    ('anova_h_energy_f30_n60/sd_earth', 2, 'decomp'),
    ('anova_h_energy_f30_n60/sd_inter', 2, 'decomp'),
    ('anova_h_energy_f45_n60/sd_earth', 2, 'decomp'),
    ('anova_h_energy_f45_n60/sd_inter', 2, 'decomp'),
    ('anova_h_energy_f15_n60/F_earth', 1, 'decomp'),
    ('anova_h_energy_f30_n60/F_earth', 1, 'decomp'),
    ('anova_h_energy_f45_n60/F_earth', 1, 'decomp'),
    ('anova_h_energy_f15_n60/df_earth', 0, 'decomp'),
    ('anova_h_energy_f15_n60/df_resid', 0, 'decomp'),
    ('anova_h_energy_f45_n60/p_earth', 2, 'decomp'),
    ('pub_x4_h_energy_f45_n60_m/min', 2, 'decomp'),
    ('pub_x4_h_energy_f45_n60_m/max', 2, 'decomp'),
    ('pub_x4_h_energy_f45_n60_m/n', None, 'decomp'),
    ('iid_h_energy_f45_n60_m/median', 2, 'decomp'),
    ('pub_x4_h_energy_f15_n60_m/min', 1, 'decomp'),
    ('pub_x4_h_energy_f15_n60_m/max', 1, 'decomp'),
]

_ONES = ("Zero One Two Three Four Five Six Seven Eight Nine Ten Eleven Twelve "
         "Thirteen Fourteen Fifteen Sixteen Seventeen Eighteen Nineteen").split()
_TENS = "_ _ Twenty Thirty Forty Fifty Sixty Seventy Eighty Ninety".split()


def number_word(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (_ONES[n % 10] if n % 10 else "")
    return _ONES[n // 100] + "Hundred" + (number_word(n % 100) if n % 100 else "")


def macro_name(path: str) -> str:
    parts = re.findall(r"[A-Za-z]+|\d+", path)
    return "nBg" + "".join(number_word(int(p)) if p.isdigit() else p[0].upper() + p[1:]
                           for p in parts)


def leaf(numbers: dict, path: str):
    key, *rest = path.split("/")
    v = numbers[key]["value"]
    for k in rest:
        v = v[k.replace("%", "/")]
    return v


def display(v, decimals) -> str:
    if decimals is None:
        if float(v) != int(v):
            raise ValueError(f"{v!r} quoted as an integer")
        return str(int(v))
    return f"{float(v):.{decimals}f}"


def write_tex(numbers: dict, path: Path) -> int:
    count = Counter(p for p, _, _ in MACROS)
    first = {}
    for p, d, _ in MACROS:
        first.setdefault(p, d)
    lines = ["% Generated by scripts/preprint_background/summarize.py - do not edit by hand.",
             "% One macro per number quoted from background_replicates/summary/numbers.json."]
    seen = set()
    for p, d, cid in MACROS:
        name = macro_name(p)
        if count[p] > 1 and d != first[p]:
            name += (number_word(d) if d is not None else "Exact") + "Dp"
        if name in seen:
            raise KeyError(f"duplicate macro {name}")
        seen.add(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{display(leaf(numbers, p), d)}}}"
                     f" % {cid}: {p}")
    path.write_text("\n".join(lines) + "\n")
    return len(seen)
