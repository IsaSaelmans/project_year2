#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Signal Detection Theory (SDT) Analysis Script
Analyzes d-prime scores across subjects and blocks for multiple stimuli

Key features:
- Calculates d-prime, criterion, hit rate, and false alarm rate
- Excludes block 1 from all analyses
- Excludes Bobby's data after block 5
- Performs repeated measures ANOVA and pairwise comparisons
- Tests performance against zero
- Generates comprehensive visualizations including d-prime averaged across stimuli

Author: Filiz Tezcan
Date: February 2, 2026
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from scipy import stats
import pingouin as pg

# Set visualization style
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.2)


# =============================================================================
# DATA FILTERING FUNCTIONS
# =============================================================================

def filter_block_1(df):
    n_excluded = (df['block'] == 1).sum()
    if n_excluded > 0:
        print(f"\nExcluding block 1: {n_excluded} rows removed")
    return df[df['block'] != 1].copy()


def filter_bobby_data(df, block_cutoff=5):
    mask = ~((df['subject'].str.contains('Bobby', case=False)) & (df['block'] > block_cutoff))
    n_excluded = (~mask).sum()
    if n_excluded > 0:
        print(f"Excluding {n_excluded} rows from Bobby after block {block_cutoff}")
    return df[mask].copy()


# =============================================================================
# SIGNAL DETECTION THEORY CALCULATIONS
# =============================================================================

def calculate_sdt_metrics(stim_presented, words, responses, correction=True, stim_no=1):
    stim_presented = np.array(stim_presented)
    words = np.array(words)
    responses = np.array(responses)
    correct_response = []
    given_responses_stim = []
    for i in range(len(stim_presented)):
        if stim_presented[i] == stim_no:
            given_responses_stim.append(responses[i])
            if stim_presented[i] == words[i]:
                correct_response.append(1)
            else:
                correct_response.append(0)
    correct_response = np.array(correct_response)
    given_responses_stim = np.array(given_responses_stim)
    hits = np.sum((correct_response == 1) & (given_responses_stim == 1))
    misses = np.sum((correct_response == 1) & (given_responses_stim == 0))
    false_alarms = np.sum((correct_response == 0) & (given_responses_stim == 1))
    correct_rejections = np.sum((correct_response == 0) & (given_responses_stim == 0))
    n_signal = hits + misses
    n_noise = false_alarms + correct_rejections
    hit_rate = hits / n_signal if n_signal > 0 else 0
    fa_rate = false_alarms / n_noise if n_noise > 0 else 0
    if correction:
        if n_signal > 0:
            if hit_rate == 0:
                hit_rate = 0.5 / n_signal
            elif hit_rate == 1:
                hit_rate = (n_signal - 0.5) / n_signal
        if n_noise > 0:
            if fa_rate == 0:
                fa_rate = 0.5 / n_noise
            elif fa_rate == 1:
                fa_rate = (n_noise - 0.5) / n_noise
    hit_rate = np.clip(hit_rate, 0.001, 0.999)
    fa_rate = np.clip(fa_rate, 0.001, 0.999)
    try:
        dprime = stats.norm.ppf(hit_rate) - stats.norm.ppf(fa_rate)
        criterion = -0.5 * (stats.norm.ppf(hit_rate) + stats.norm.ppf(fa_rate))
    except:
        print(f"Warning: Could not calculate d-prime. HR={hit_rate:.4f}, FAR={fa_rate:.4f}")
        dprime = np.nan
        criterion = np.nan
    return {
        'hits': hits, 'misses': misses, 'false_alarms': false_alarms,
        'correct_rejections': correct_rejections, 'n_signal': n_signal,
        'n_noise': n_noise, 'hit_rate': hit_rate, 'fa_rate': fa_rate,
        'dprime': dprime, 'criterion': criterion
    }


def calculate_dprime_by_block(stim_file, word_file, response_file,
                              n_blocks=8, has_header=False, stim_no=1,
                              subject_id=None, max_block=None):
    if has_header:
        stim_df = pd.read_excel(stim_file)
        word_df = pd.read_excel(word_file)
        response_df = pd.read_excel(response_file)
    else:
        stim_df = pd.read_excel(stim_file, header=None)
        word_df = pd.read_excel(word_file, header=None)
        response_df = pd.read_excel(response_file, header=None)
    print(f"  File shapes - Stim: {stim_df.shape}, Word: {word_df.shape}, Response: {response_df.shape}")
    if stim_df.shape != response_df.shape:
        print("  Warning: Stimulus and response files have different shapes!")
    results_list = []
    actual_n_blocks = min(stim_df.shape[1], response_df.shape[1], n_blocks)
    if max_block is not None:
        actual_n_blocks = min(actual_n_blocks, max_block)
        print(f"  Limiting to {max_block} blocks for {subject_id}")
    for block_idx in range(actual_n_blocks):
        block_num = block_idx + 1
        stimulus_data = stim_df.iloc[:, block_idx].dropna().values / 12
        stimulus_data = stimulus_data.astype(int)
        word_data = word_df.iloc[:, block_idx].dropna().values
        response_data = response_df.iloc[:, block_idx].dropna().values
        response_data[response_data == 89] = 1
        response_data[response_data == 78] = 0
        if len(stimulus_data) == 0 or len(response_data) == 0:
            print(f"  Warning: No data found for block {block_num}")
            continue
        sdt_metrics = calculate_sdt_metrics(stimulus_data, word_data, response_data, stim_no=stim_no)
        sdt_metrics['block'] = block_num
        results_list.append(sdt_metrics)
        print(f"\n  Block {block_num}:")
        print(f"    Trials: {len(stimulus_data)}")
        print(f"    Hits: {sdt_metrics['hits']}/{sdt_metrics['n_signal']} (HR: {sdt_metrics['hit_rate']:.3f})")
        print(f"    FAs: {sdt_metrics['false_alarms']}/{sdt_metrics['n_noise']} (FAR: {sdt_metrics['fa_rate']:.3f})")
        print(f"    d': {sdt_metrics['dprime']:.3f}, c: {sdt_metrics['criterion']:.3f}")
    results_df = pd.DataFrame(results_list)
    column_order = ['block', 'dprime', 'criterion', 'hit_rate', 'fa_rate',
                    'hits', 'misses', 'false_alarms', 'correct_rejections', 'n_signal', 'n_noise']
    results_df = results_df[column_order]
    return results_df


def calculate_dprime_multiple_subjects(folder_path,
                                       stim_filename_pattern='_Presentation_order_audio.xlsx',
                                       word_filename_pattern='_Presentation_word.xlsx',
                                       response_filename_pattern='_Answers.xlsx',
                                       n_blocks=8, has_header=False, stim_no=1):
    folder = Path(folder_path)
    all_results = []
    subfolders = [f for f in folder.iterdir() if f.is_dir()]
    print(f"Found {len(subfolders)} subfolders")
    print("="*60)
    for subfolder in sorted(subfolders):
        subject_id = subfolder.name
        print(f"\nProcessing: {subject_id}")
        print("-"*60)
        max_block = None
        if 'Bobby' in subject_id or 'bobby' in subject_id.lower():
            max_block = 5
            print(f"  NOTE: Limiting Bobby's data to blocks 1-{max_block}")
        stim_files = [f for f in os.listdir(subfolder) if f.endswith(stim_filename_pattern)]
        word_files = [f for f in os.listdir(subfolder) if f.endswith(word_filename_pattern)]
        response_files = [f for f in os.listdir(subfolder) if f.endswith(response_filename_pattern)]
        if not stim_files:
            print(f"  Warning: No stimulus file found")
            continue
        if not response_files:
            print(f"  Warning: No response file found")
            continue
        stim_file = stim_files[0]
        word_file = word_files[0]
        response_file = response_files[0]
        try:
            subject_results = calculate_dprime_by_block(
                os.path.join(subfolder, stim_file),
                os.path.join(subfolder, word_file),
                os.path.join(subfolder, response_file),
                n_blocks=n_blocks, has_header=has_header, stim_no=stim_no,
                subject_id=subject_id, max_block=max_block
            )
            subject_results['subject'] = subject_id
            all_results.append(subject_results)
        except Exception as e:
            print(f"  Error processing {subject_id}: {e}")
            import traceback
            traceback.print_exc()
            continue
    if len(all_results) > 0:
        combined_df = pd.concat(all_results, ignore_index=True)
        cols = ['subject', 'block'] + [col for col in combined_df.columns if col not in ['subject', 'block']]
        combined_df = combined_df[cols]
        return combined_df
    else:
        print("\nNo data processed!")
        return pd.DataFrame()


# =============================================================================
# STATISTICAL ANALYSIS FUNCTIONS
# =============================================================================

def perform_anova(df, metric='dprime'):
    print("\n" + "="*60)
    print(f"REPEATED MEASURES ANOVA - {metric.upper()}")
    print("="*60)
    aov = pg.rm_anova(dv=metric, within='block', subject='subject', data=df)
    print("\nANOVA Results:")
    print(aov)
    if 'np2' in aov.columns:
        print(f"\nPartial Eta-Squared: {aov['np2'].values[0]:.4f}")
    elif 'ng2' in aov.columns:
        print(f"\nGeneralized Eta-Squared: {aov['ng2'].values[0]:.4f}")
    return aov


def perform_pairwise_comparisons(df, metric='dprime'):
    print("\n" + "="*60)
    print(f"PAIRWISE COMPARISONS (Bonferroni corrected) - {metric.upper()}")
    print("="*60)
    pairwise = pg.pairwise_tests(
        dv=metric, within='block', subject='subject', data=df,
        padjust='bonf', effsize='hedges'
    )
    print("\nPairwise Comparisons:")
    print(pairwise[['Contrast', 'A', 'B', 'T', 'p-unc', 'p-corr', 'hedges']])
    return pairwise


def test_against_zero(df, metric='dprime'):
    print("\n" + "="*60)
    print(f"ONE-SAMPLE T-TEST AGAINST ZERO - {metric.upper()}")
    print("="*60)
    results_list = []
    for block in sorted(df['block'].unique()):
        block_data = df[df['block'] == block][metric]
        t_stat, p_val = stats.ttest_1samp(block_data, 0)
        mean_val = block_data.mean()
        std_val = block_data.std()
        n = len(block_data)
        cohens_d = mean_val / std_val
        sem = stats.sem(block_data)
        ci = stats.t.interval(0.95, n-1, loc=mean_val, scale=sem)
        results_list.append({
            'block': block, 'mean': mean_val, 'std': std_val, 'n': n,
            't_statistic': t_stat, 'p_value': p_val, 'cohens_d': cohens_d,
            'ci_lower': ci[0], 'ci_upper': ci[1]
        })
        sig_marker = ('***' if p_val < 0.001 else '**' if p_val < 0.01 else
                      '*' if p_val < 0.05 else 'ns')
        print(f"\nBlock {block}:")
        print(f"  Mean: {mean_val:.4f} (SD: {std_val:.4f})")
        print(f"  95% CI: [{ci[0]:.4f}, {ci[1]:.4f}]")
        print(f"  t({n-1}) = {t_stat:.4f}, p = {p_val:.4f} {sig_marker}")
        print(f"  Cohen's d = {cohens_d:.4f}")
    return pd.DataFrame(results_list)


# =============================================================================
# PLOTTING FUNCTIONS
# =============================================================================

def plot_results_single(df, save_path=None, metric='dprime', stim_label=''):
    """
    Plot metric scores with error bars and vs-zero significance stars.
    y-axis always includes zero so the red reference line is visible.
    """
    fig, ax = plt.subplots(figsize=(14, 8))

    summary = df.groupby('block')[metric].agg(['mean', 'sem']).reset_index()
    blocks  = sorted(df['block'].unique())

    ax.errorbar(summary['block'], summary['mean'], yerr=summary['sem'],
                fmt='o-', color='black', linewidth=3, markersize=12,
                capsize=6, capthick=2.5, label='Mean \u00b1 SEM', zorder=10)

    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.7,
               label='Zero reference')

    y_max   = df[metric].max()
    y_min   = min(df[metric].min(), 0)   # always include zero so red line is visible
    y_range = y_max - y_min if (y_max - y_min) != 0 else 1.0

    # One-sample t-tests vs zero
    for block in blocks:
        block_data = df[df['block'] == block][metric].dropna()
        t_stat, p_val = stats.ttest_1samp(block_data, 0)
        sig_marker = ('***' if p_val < 0.001 else '**' if p_val < 0.01 else
                      '*'   if p_val < 0.05  else 'ns')
        if sig_marker == 'ns':
            continue
        mean_val = summary.loc[summary['block'] == block, 'mean'].values[0]
        sem_val  = summary.loc[summary['block'] == block, 'sem'].values[0]
        if mean_val >= 0:
            y_pos, va = mean_val + sem_val + 0.06 * y_range, 'bottom'
        else:
            y_pos, va = mean_val - sem_val - 0.06 * y_range, 'top'
        ax.text(block, y_pos, sig_marker,
                ha='center', va=va, fontsize=13, fontweight='bold', color='red')

    from matplotlib.lines import Line2D
    star_handle = Line2D([], [], color='red', marker='*', linestyle='None',
                         markersize=10, label='vs zero (* p<.05, ** p<.01, *** p<.001)')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [star_handle], loc='upper left', fontsize=9, framealpha=0.9)

    ax.set_xlabel('Block', fontsize=14, fontweight='bold')
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=14, fontweight='bold')
    ax.set_title(f'{metric.replace("_", " ").title()} Across Blocks {stim_label}\n'
                 '(Red stars: significantly different from zero)',
                 fontsize=16, fontweight='bold', pad=20)
    ax.set_xticks(blocks)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.05, 9])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nFigure saved to: {save_path}")
    plt.show()


def plot_all_stim_combined(all_dfs_dict, metric='dprime', save_path=None):
    fig, ax = plt.subplots(figsize=(14, 8))
    colors = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', '#0072B2', '#D55E00', '#CC79A7']
    for idx, (stim_no, df) in enumerate(sorted(all_dfs_dict.items())):
        summary = df.groupby('block')[metric].agg(['mean', 'sem']).reset_index()
        ax.errorbar(summary['block'], summary['mean'], yerr=summary['sem'],
                    fmt='o-', color=colors[idx], linewidth=2.5, markersize=10,
                    capsize=5, capthick=2, label=f'Stimulus {stim_no}', alpha=0.8, zorder=5)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Zero reference')
    ax.set_xlabel('Block', fontsize=14, fontweight='bold')
    ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=14, fontweight='bold')
    ax.set_title(f'{metric.replace("_", " ").title()} Across Blocks - All Stimuli\n(Block 1 excluded)',
                 fontsize=16, fontweight='bold', pad=20)
    all_blocks = []
    for df in all_dfs_dict.values():
        all_blocks.extend(df['block'].unique())
    ax.set_xticks(sorted(set(all_blocks)))
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3)

    # Ensure zero is visible
    all_vals = pd.concat(all_dfs_dict.values())[metric]
    y_min = min(all_vals.min(), 0)
    y_max = all_vals.max()
    y_range = y_max - y_min if (y_max - y_min) != 0 else 1.0
    ax.set_ylim([-0.05, 9])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\nCombined figure saved to: {save_path}")
    plt.show()


def plot_averaged_across_stimuli(all_dfs_dict, metric='dprime', save_path=None):
    """
    Plot d-prime averaged across all stimuli per block.
    Red stars: vs zero. Black bars: post-hoc vs block 2 (Bonferroni).
    y-axis always includes zero so the red reference line is visible.
    """
    from matplotlib.lines import Line2D

    combined_list = []
    for stim_no, df in all_dfs_dict.items():
        tmp = df[['subject', 'block', metric]].copy()
        tmp['stimulus'] = stim_no
        combined_list.append(tmp)
    combined_df = pd.concat(combined_list, ignore_index=True)

    avg_df = (combined_df
              .groupby(['subject', 'block'])[metric]
              .mean()
              .reset_index()
              .rename(columns={metric: metric + '_avg'}))

    metric_avg = metric + '_avg'
    summary    = avg_df.groupby('block')[metric_avg].agg(['mean', 'sem']).reset_index()
    blocks     = sorted(avg_df['block'].unique())
    ref_block  = blocks[0]

    # Tests vs zero
    print("\n" + "="*60)
    print("D-PRIME AVERAGED ACROSS STIMULI - TESTS AGAINST ZERO")
    print("="*60)
    zero_tests = []
    for block in blocks:
        block_data = avg_df[avg_df['block'] == block][metric_avg].dropna()
        t_stat, p_val = stats.ttest_1samp(block_data, 0)
        mean_val   = block_data.mean()
        n          = len(block_data)
        sig_marker = ('***' if p_val < 0.001 else '**' if p_val < 0.01 else
                      '*'   if p_val < 0.05  else 'ns')
        zero_tests.append({'block': block, 'mean': mean_val, 'n': n,
                           't_statistic': t_stat, 'p_value': p_val, 'sig_marker': sig_marker})
        print("Block %s: M = %.4f, t(%d) = %.3f, p = %.4f  %s" %
              (block, mean_val, n - 1, t_stat, p_val, sig_marker))
    zero_tests_df = pd.DataFrame(zero_tests)

    # Post-hoc vs block 2
    compare_blocks = [b for b in blocks if b != ref_block]
    n_comparisons  = len(compare_blocks)
    print("\n" + "="*60)
    print("POST-HOC: each block vs block %s (Bonferroni, %d comparisons)" %
          (ref_block, n_comparisons))
    print("="*60)
    pairwise_results = []
    for block in compare_blocks:
        merged = avg_df[avg_df['block'].isin([ref_block, block])].pivot(
            index='subject', columns='block', values=metric_avg).dropna()
        if len(merged) < 2:
            print("  Block %s vs Block %s: insufficient data, skipped" % (ref_block, block))
            continue
        t_stat, p_unc = stats.ttest_rel(merged[block], merged[ref_block])
        p_corr     = min(p_unc * n_comparisons, 1.0)
        n          = len(merged)
        diff       = merged[block] - merged[ref_block]
        cohens_d   = diff.mean() / diff.std(ddof=1)
        sig_marker = ('***' if p_corr < 0.001 else '**' if p_corr < 0.01 else
                      '*'   if p_corr < 0.05  else 'ns')
        pairwise_results.append({'block': block, 'n': n, 't': t_stat,
                                  'p_unc': p_unc, 'p_corr': p_corr,
                                  'cohens_d': cohens_d, 'sig_marker': sig_marker})
        print("  Block %s vs Block %s: t(%d) = %.3f, p-unc = %.4f, p-corr = %.4f, d = %.3f  %s" %
              (ref_block, block, n - 1, t_stat, p_unc, p_corr, cohens_d, sig_marker))
    pairwise_df = pd.DataFrame(pairwise_results)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.errorbar(summary['block'], summary['mean'], yerr=summary['sem'],
                fmt='o-', color='black', linewidth=3, markersize=12,
                capsize=6, capthick=2.5, label='Mean \u00b1 SEM', zorder=10)
    ax.axhline(y=0, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Zero reference')

    y_max   = avg_df[metric_avg].max()
    y_min   = min(avg_df[metric_avg].min(), 0)   # always include zero so red line is visible
    y_range = y_max - y_min if (y_max - y_min) != 0 else 1.0

    # Red stars: vs zero
    for _, row in zero_tests_df.iterrows():
        if row['sig_marker'] == 'ns':
            continue
        block    = row['block']
        mean_val = row['mean']
        sem_val  = summary.loc[summary['block'] == block, 'sem'].values[0]
        if mean_val >= 0:
            y_pos, va = mean_val + sem_val + 0.05 * y_range, 'bottom'
        else:
            y_pos, va = mean_val - sem_val - 0.05 * y_range, 'top'
        ax.text(block, y_pos, row['sig_marker'],
                ha='center', va=va, fontsize=13, fontweight='bold', color='red')

    # Black bracket bars: post-hoc vs block 2
    sig_pairs = pairwise_df[pairwise_df['sig_marker'] != 'ns'] if len(pairwise_df) else pairwise_df
    if len(sig_pairs) > 0:
        bar_base = y_max + 0.22 * y_range
        bar_step = 0.11 * y_range
        tick_h   = 0.025 * y_range
        for i, (_, row) in enumerate(sig_pairs.iterrows()):
            b     = row['block']
            bar_y = bar_base + i * bar_step
            ax.plot([ref_block, b],        [bar_y, bar_y],          'k-', linewidth=1.5)
            ax.plot([ref_block, ref_block], [bar_y - tick_h, bar_y], 'k-', linewidth=1.5)
            ax.plot([b, b],                [bar_y - tick_h, bar_y],  'k-', linewidth=1.5)
            ax.text((ref_block + b) / 2, bar_y + 0.012 * y_range,
                    row['sig_marker'], ha='center', va='bottom',
                    fontsize=12, fontweight='bold', color='black')
        top_bar = bar_base + len(sig_pairs) * bar_step
    else:
        print("\nNo significant post-hoc differences vs block 2 after Bonferroni correction.")
        top_bar = y_max + 0.22 * y_range

    ax.set_xlabel('Block', fontsize=14, fontweight='bold')
    ax.set_ylabel("d' (averaged across stimuli)", fontsize=14, fontweight='bold')
    ax.set_title(
        "d' Averaged Across Stimuli\n"
        "(Red stars: vs zero; black bars: post-hoc vs block 2, Bonferroni-corrected)",
        fontsize=15, fontweight='bold', pad=20
    )
    ax.set_xticks(blocks)

    star_handle = Line2D([], [], color='red', marker='*', linestyle='None',
                         markersize=10, label='vs zero (* p<.05, ** p<.01, *** p<.001)')
    bar_handle  = Line2D([], [], color='black', linestyle='-', linewidth=1.5,
                         label='vs block %s, post-hoc (Bonferroni)' % ref_block)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles=handles + [star_handle, bar_handle], loc='upper right', fontsize=10, framealpha=0.9)

    ax.grid(True, alpha=0.3)
    ax.set_ylim([-0.05, 9])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print("\nAveraged-across-stimuli figure saved to: %s" % save_path)
    plt.show()


# =============================================================================
# MAIN ANALYSIS FUNCTION
# =============================================================================

def main():
    """Main analysis pipeline."""
    import sys

    folder_path = '/Users/filiztezcan/Desktop/Postdoc_Maastricht/Courses/Project/Project_Year2/Results'
    log_path = os.path.join(folder_path, 'sdt_analysis_log.txt')

    class Tee:
        def __init__(self, *files):
            self.files = files
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        def flush(self):
            for f in self.files:
                f.flush()

    log_file = open(log_path, 'w')
    original_stdout = sys.__stdout__
    sys.stdout = Tee(original_stdout, log_file)

    try:
        _main_body(folder_path)
    finally:
        sys.stdout = original_stdout
        log_file.close()
        print(f"\nLog saved to: {log_path}")


def _main_body(folder_path):
    """Main analysis logic (called by main after logging is set up)."""
    print("="*80)
    print("SIGNAL DETECTION THEORY ANALYSIS")
    print("Note: Block 1 is EXCLUDED from all analyses")
    print("="*80)

    all_dfs = {}

    for stim_no in range(1, 8):
        print("\n" + "="*80)
        print(f"PROCESSING STIMULUS {stim_no}")
        print("="*80)

        df = calculate_dprime_multiple_subjects(
            folder_path, n_blocks=8, has_header=False, stim_no=stim_no
        )
        df = filter_block_1(df)
        all_dfs[stim_no] = df

        plot_results_single(
            df, save_path=None, metric='dprime',
            stim_label=f'(Stimulus {stim_no}, Block 1 excluded)'
        )

    print("\n" + "="*80)
    print("CROSS-STIMULUS ANALYSES")
    print("="*80)

    plot_all_stim_combined(all_dfs, metric='dprime', save_path=None)
    plot_averaged_across_stimuli(all_dfs, metric='dprime', save_path=None)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)


if __name__ == "__main__":
    main()