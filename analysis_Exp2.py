#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SDT Analysis — Session 1 & Session 2
Reads pre-computed d-prime values from one Excel file per participant,
averages across participants per block, and:
  - Prints and logs descriptive statistics
  - One-sample t-tests vs zero per block
  - Post-hoc paired t-tests vs reference block (Bonferroni-corrected)
  - Plots mean +/- SEM with red stars (vs zero) and black bars (post-hoc)

Statistical results are written to sdt_analysis_log.txt in the Results folder.

Author: Filiz Tezcan
"""

import os
import sys
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.lines import Line2D

sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


# =============================================================================
# CONFIGURATION — edit here
# =============================================================================

SESSION1_FOLDER  = '/Users/filiztezcan/Desktop/Results/Session1'
SESSION2_FOLDER  = '/Users/filiztezcan/Desktop/Results/Session2'
DPRIME_COL       = 'dprime'   # column name for d-prime in the Excel files
BLOCK_COL        = 'Block'    # column name for block number
SESSION1_EXCLUDE = 1          # block to exclude from Session 1 (None = keep all)
SESSION2_EXCLUDE = None       # keep all 5 blocks for Session 2
SAVE_PATH_S1     = None       # e.g. '/Users/filiztezcan/Desktop/session1_dprime.png'
SAVE_PATH_S2     = None       # e.g. '/Users/filiztezcan/Desktop/session2_dprime.png'


# =============================================================================
# STEP 1 — LOAD DATA
# =============================================================================

def load_all_participants(folder, dprime_col=DPRIME_COL, block_col=BLOCK_COL,
                          exclude_block=None):
    """
    Read all .xlsx files in folder. Each file = one participant.
    Returns a long-format DataFrame: subject | block | dprime
    """
    files = sorted(glob.glob(os.path.join(folder, '*.xlsx')))
    if not files:
        raise FileNotFoundError(f"No .xlsx files found in: {folder}")

    print(f"Found {len(files)} participant file(s):")
    records = []

    for fpath in files:
        subject = Path(fpath).stem
        print(f"  Reading: {subject}")

        df = pd.read_excel(fpath)

        for col in [block_col, dprime_col]:
            if col not in df.columns:
                raise ValueError(
                    f"Column '{col}' not found in {fpath}.\n"
                    f"Available columns: {list(df.columns)}"
                )

        df = df[[block_col, dprime_col]].copy()
        df.columns = ['block', 'dprime']
        df['subject'] = subject

        if exclude_block is not None:
            before = len(df)
            df = df[df['block'] != exclude_block]
            n_dropped = before - len(df)
            if n_dropped:
                print(f"    -> Block {exclude_block} excluded ({n_dropped} row(s))")

        records.append(df)

    combined = pd.concat(records, ignore_index=True)
    combined = combined[['subject', 'block', 'dprime']]

    print(f"\nTotal rows loaded (after exclusions): {len(combined)}")
    print(f"Subjects  : {combined['subject'].nunique()}")
    print(f"Subjects  : {sorted(combined['subject'].unique())}")
    print(f"Blocks    : {sorted(combined['block'].unique())}")
    return combined


# =============================================================================
# STEP 2 — DESCRIPTIVE STATISTICS
# =============================================================================

def print_descriptives(df):
    print("\n" + "="*60)
    print("DESCRIPTIVE STATISTICS BY BLOCK (d-prime)")
    print("="*60)
    desc = df.groupby('block')['dprime'].agg(
        n='count', mean='mean', std='std',
        sem=lambda x: stats.sem(x),
        ci95_lower=lambda x: stats.t.interval(0.95, len(x)-1,
                                               loc=x.mean(),
                                               scale=stats.sem(x))[0],
        ci95_upper=lambda x: stats.t.interval(0.95, len(x)-1,
                                               loc=x.mean(),
                                               scale=stats.sem(x))[1],
    )
    pd.set_option('display.float_format', '{:.4f}'.format)
    pd.set_option('display.width', 120)
    print(desc.to_string())
    return desc


# =============================================================================
# STEP 3 — STATISTICAL TESTS
# =============================================================================

def test_vs_zero(df):
    """One-sample t-test against zero for each block."""
    print("\n" + "="*60)
    print("ONE-SAMPLE T-TESTS VS ZERO")
    print("="*60)

    results = []
    for block in sorted(df['block'].unique()):
        data = df[df['block'] == block]['dprime'].dropna()
        t, p = stats.ttest_1samp(data, 0)
        n    = len(data)
        m    = data.mean()
        sd   = data.std(ddof=1)
        sem  = stats.sem(data)
        ci   = stats.t.interval(0.95, n - 1, loc=m, scale=sem)
        d    = m / sd   # Cohen's d vs zero
        sig  = ('***' if p < 0.001 else '**' if p < 0.01 else
                '*'   if p < 0.05  else 'ns')
        results.append(dict(block=block, n=n, mean=m, std=sd, sem=sem,
                            ci95_lower=ci[0], ci95_upper=ci[1],
                            t=t, p=p, cohens_d=d, sig=sig))
        print(f"\n  Block {block:2d}:")
        print(f"    M = {m:.4f}, SD = {sd:.4f}, SEM = {sem:.4f}")
        print(f"    95% CI: [{ci[0]:.4f}, {ci[1]:.4f}]")
        print(f"    t({n-1}) = {t:.4f}, p = {p:.4f}  {sig}")
        print(f"    Cohen's d = {d:.4f}")

    return pd.DataFrame(results)


def posthoc_vs_ref(df, ref_block):
    """
    Paired t-tests: each block vs. ref_block.
    Bonferroni-corrected over the number of comparisons made.
    """
    blocks_to_compare = [b for b in sorted(df['block'].unique()) if b != ref_block]
    n_comp = len(blocks_to_compare)

    print(f"\n" + "="*60)
    print(f"POST-HOC: each block vs block {ref_block} "
          f"(Bonferroni-corrected, {n_comp} comparisons)")
    print("="*60)

    results = []
    for block in blocks_to_compare:
        merged = (df[df['block'].isin([ref_block, block])]
                  .pivot(index='subject', columns='block', values='dprime')
                  .dropna())
        if len(merged) < 2:
            print(f"  Block {ref_block} vs Block {block}: "
                  "insufficient paired data, skipped")
            continue

        t, p_unc = stats.ttest_rel(merged[block], merged[ref_block])
        p_corr   = min(p_unc * n_comp, 1.0)
        n        = len(merged)
        diff     = merged[block] - merged[ref_block]
        d        = diff.mean() / diff.std(ddof=1)
        sig      = ('***' if p_corr < 0.001 else '**' if p_corr < 0.01 else
                    '*'   if p_corr < 0.05  else 'ns')
        results.append(dict(block=block, n=n, mean_diff=diff.mean(),
                            t=t, p_unc=p_unc, p_corr=p_corr,
                            cohens_d=d, sig=sig))
        print(f"\n  Block {ref_block} vs Block {block:2d}:")
        print(f"    Mean difference = {diff.mean():.4f}")
        print(f"    t({n-1}) = {t:.4f}, p-unc = {p_unc:.4f}, "
              f"p-corr (Bonf.) = {p_corr:.4f}  {sig}")
        print(f"    Cohen's d = {d:.4f}")

    print("\n" + "-"*60)
    print("SUMMARY TABLE (post-hoc):")
    posthoc_df = pd.DataFrame(results)
    if len(posthoc_df):
        print(posthoc_df[['block', 'n', 'mean_diff', 't', 'p_unc',
                           'p_corr', 'cohens_d', 'sig']].to_string(index=False))
    return posthoc_df, ref_block


# =============================================================================
# STEP 4 — PLOT
# =============================================================================

def plot_dprime(df, zero_tests, posthoc, ref_block,
                session_label='Session', save_path=None):
    """
    Plot mean +/- SEM d-prime per block.
    Red stars  : blocks significantly different from zero.
    Black bars : post-hoc comparisons vs ref_block that survive Bonferroni.
    y-axis always includes zero so the red reference line is visible.
    """
    summary = (df.groupby('block')['dprime']
               .agg(mean='mean', sem=lambda x: stats.sem(x))
               .reset_index())
    blocks = sorted(df['block'].unique())

    fig, ax = plt.subplots(figsize=(12, 7))

    ax.errorbar(summary['block'], summary['mean'], yerr=summary['sem'],
                fmt='o-', color='black', linewidth=3, markersize=11,
                capsize=6, capthick=2.5, label="Mean +/- SEM", zorder=10)

    ax.axhline(0, color='red', linestyle='--', linewidth=2,
               alpha=0.7, label='Zero reference')

    y_vals  = df['dprime'].dropna()
    y_max   = y_vals.max()
    y_min   = min(y_vals.min(), 0)   # always include zero so red line is visible
    y_range = (y_max - y_min) if (y_max - y_min) > 0 else 1.0

    # Red stars: vs zero
    for _, row in zero_tests.iterrows():
        if row['sig'] == 'ns':
            continue
        blk      = row['block']
        mean_val = row['mean']
        sem_val  = summary.loc[summary['block'] == blk, 'sem'].values[0]
        if mean_val >= 0:
            y_pos, va = mean_val + sem_val + 0.06 * y_range, 'bottom'
        else:
            y_pos, va = mean_val - sem_val - 0.06 * y_range, 'top'
        ax.text(blk, y_pos, row['sig'],
                ha='center', va=va, fontsize=13,
                fontweight='bold', color='red')

    # Black bracket bars: post-hoc vs ref block
    sig_posthoc = posthoc[posthoc['sig'] != 'ns'] if len(posthoc) else posthoc
    if len(sig_posthoc) > 0:
        bar_base = y_max + 0.22 * y_range
        bar_step = 0.11 * y_range
        tick_h   = 0.025 * y_range
        for i, (_, row) in enumerate(sig_posthoc.iterrows()):
            b     = row['block']
            bar_y = bar_base + i * bar_step
            ax.plot([ref_block, b],          [bar_y, bar_y],          'k-', lw=1.5)
            ax.plot([ref_block, ref_block],   [bar_y - tick_h, bar_y], 'k-', lw=1.5)
            ax.plot([b, b],                   [bar_y - tick_h, bar_y], 'k-', lw=1.5)
            ax.text((ref_block + b) / 2, bar_y + 0.012 * y_range,
                    row['sig'], ha='center', va='bottom',
                    fontsize=12, fontweight='bold', color='black')
        top_bar = bar_base + len(sig_posthoc) * bar_step
    else:
        print(f"\nNo significant post-hoc differences vs block {ref_block} "
              "after Bonferroni correction.")
        top_bar = y_max + 0.22 * y_range

    star_h = Line2D([], [], color='red', marker='*', linestyle='None',
                    markersize=10,
                    label='vs zero (* p<.05, ** p<.01, *** p<.001)')
    bar_h  = Line2D([], [], color='black', linestyle='-', linewidth=1.5,
                    label=f'vs block {ref_block}, post-hoc (Bonferroni)')
    handles, _ = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [star_h, bar_h], fontsize=10, framealpha=0.9)

    ax.set_xlabel('Block', fontsize=14, fontweight='bold')
    ax.set_ylabel("d'", fontsize=14, fontweight='bold')
    ax.set_title(
        f"d' per Block — {session_label}\n"
        f"(Red stars: vs zero; black bars: post-hoc vs block {ref_block}, "
        "Bonferroni-corrected)",
        fontsize=14, fontweight='bold', pad=18
    )
    ax.set_xticks(blocks)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.05, 9])

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")

    plt.show()


# =============================================================================
# MAIN
# =============================================================================

def run_session(folder, session_label, exclude_block, ref_block, save_path):
    """Load, analyse, and plot one session."""
    print("\n" + "="*60)
    print(f"SESSION: {session_label}")
    print(f"Folder : {folder}")
    print(f"Exclude block: {exclude_block}")
    print("="*60)

    df               = load_all_participants(folder, exclude_block=exclude_block)
    print_descriptives(df)
    zero_tests       = test_vs_zero(df)
    posthoc, ref_blk = posthoc_vs_ref(df, ref_block=ref_block)

    # Summary of significant results
    print("\n" + "="*60)
    print(f"SIGNIFICANCE SUMMARY — {session_label}")
    print("="*60)
    sig_zero = zero_tests[zero_tests['sig'] != 'ns']
    if len(sig_zero):
        print(f"Blocks significantly > 0: "
              f"{list(sig_zero['block'])} "
              f"(p-values: {[f'{p:.4f}' for p in sig_zero['p']]})")
    else:
        print("No blocks significantly different from zero.")

    if len(posthoc):
        sig_ph = posthoc[posthoc['sig'] != 'ns']
        if len(sig_ph):
            print(f"Significant post-hoc vs block {ref_blk}: "
                  f"blocks {list(sig_ph['block'])} "
                  f"(p-corr: {[f'{p:.4f}' for p in sig_ph['p_corr']]})")
        else:
            print(f"No significant post-hoc differences vs block {ref_blk} "
                  "after Bonferroni correction.")

    plot_dprime(df, zero_tests, posthoc, ref_blk,
                session_label=session_label, save_path=save_path)


def main():
    # Log goes to the parent of Session1 folder (i.e. the Results folder)
    log_dir  = str(Path(SESSION1_FOLDER).parent)
    log_path = os.path.join(log_dir, 'sdt_analysis_log.txt')

    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj); f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    log_file        = open(log_path, 'w')
    original_stdout = sys.__stdout__
    sys.stdout      = Tee(original_stdout, log_file)

    try:
        print("="*60)
        print("SDT ANALYSIS — SESSION 1 & SESSION 2")
        print("="*60)

        # Session 1: exclude block 1, post-hoc vs block 2
        run_session(
            folder        = SESSION1_FOLDER,
            session_label = 'Session 1',
            exclude_block = SESSION1_EXCLUDE,
            ref_block     = 2,
            save_path     = SAVE_PATH_S1,
        )

        # Session 2: keep all blocks, post-hoc vs block 1
        run_session(
            folder        = SESSION2_FOLDER,
            session_label = 'Session 2',
            exclude_block = SESSION2_EXCLUDE,
            ref_block     = 1,
            save_path     = SAVE_PATH_S2,
        )

        print("\n" + "="*60)
        print("ANALYSIS COMPLETE")
        print(f"Log saved to: {log_path}")
        print("="*60)

    finally:
        sys.stdout = original_stdout
        log_file.close()


if __name__ == '__main__':
    main()