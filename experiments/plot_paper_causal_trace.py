"""Paper-figure version of causal-tracing heatmap.

Hard-coded 2x2 model grid (4 models, 3 kinds each → 2 rows x 6 cols total),
ROME-style aesthetics: Purples/Greens/Reds cmaps per kind, per-panel
colorbar with values, descriptive token-position row labels, per-kind
x-axis labels. Per-model vmax (shared across the 3 kinds within one
model) so each model's internal pattern is visible without cross-model
magnitude artifacts.

Layout:
                      AR                          MDM
    Pair 1 (8B/32L):  LLaMA-3-8B (row 0, cols 0-2)  | LLaDA-8B (row 1, cols 0-2)
    Pair 2 (7B/28L):  Qwen2.5-7B (row 0, cols 3-5)  | Dream-v0-7B (row 1, cols 3-5)

User-asked order: row 0 = LLaMA, Qwen   row 1 = LLaDA, Dream.
"""

import argparse
import os
from glob import glob

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROW_LABELS = [
    '1st subj',
    'Mid subj',
    'Last subj',
    '1st after',
    'Further',
    'last',
]
ROW_KEYS = ['1st_subj', 'mid_subj', 'last_subj', '1st_after', 'further', 'answer']

KINDS = ['', 'mlp', 'attn']
KIND_CMAP = {'': 'Purples', 'mlp': 'Greens', 'attn': 'Reds'}
KIND_TITLE = {
    '': r'normAIE of $h^{(l)}_i$',
    'mlp': 'normAIE of MLP',
    'attn': 'normAIE of Attn',
}
KIND_SHORT = {'': 'Hidden', 'mlp': 'MLP', 'attn': 'Attn'}
GLOBAL_VMAX = 100.0  # uniform scale across all models / kinds
KIND_XLABEL = {
    '': 'patched layer',
    'mlp': 'center of 10 MLP layers',
    'attn': 'center of 10 Attn layers',
}


def collect_recovery_heatmap(cases_dir, kind=''):
    """Per-fact recovery normalization, then mean over facts. Returns (6, n_layers)."""
    suffix = f'_{kind}' if kind else ''
    fact_files = [
        f for f in sorted(glob(f'{cases_dir}/knowledge_*.npz'))
        if (
            f.endswith(f'{suffix}.npz')
            and (kind or (not f.endswith('_mlp.npz') and not f.endswith('_attn.npz')))
        )
    ]
    rows = {k: [] for k in ROW_KEYS}
    n_layers = None
    for ff in fact_files:
        d = np.load(ff, allow_pickle=True)
        if not d['correct_prediction']:
            continue
        high = float(d['high_score'])
        low = float(d['low_score'])
        if high - low < 1e-8:
            continue
        scores = (d['scores'] - low) / (high - low) * 100.0
        n_layers = scores.shape[1]
        s = d['subject_range']
        first_subj, last_subj = int(s[0]), int(s[1]) - 1
        n_tok = scores.shape[0]
        ans_pos = int(d['prompt_len']) if 'prompt_len' in d.files else n_tok - 1

        rows['1st_subj'].append(scores[first_subj])
        for t in range(first_subj + 1, last_subj):
            rows['mid_subj'].append(scores[t])
        if last_subj > first_subj:
            rows['last_subj'].append(scores[last_subj])
        if last_subj + 1 < n_tok and last_subj + 1 != ans_pos:
            rows['1st_after'].append(scores[last_subj + 1])
        for t in range(last_subj + 2, ans_pos):
            rows['further'].append(scores[t])
        rows['answer'].append(scores[ans_pos])

    if n_layers is None:
        return None
    matrix = []
    for key in ROW_KEYS:
        if rows[key]:
            matrix.append(np.stack(rows[key]).mean(axis=0))
        else:
            matrix.append(np.full(n_layers, np.nan))
    return np.stack(matrix, axis=0)


# (cases_dir, display label, grid_row, grid_col_start)
DEFAULT_MODELS = [
    ('results/CausalTrace/ns3_r0_meta-llama_Meta-Llama-3-8B-Instruct/cases',
     'LLaMA-3-8B',     0, 0),
    ('results/CausalTrace/ns3_r0_Qwen_Qwen2.5-7B-Instruct/cases',
     'Qwen2.5-7B',     0, 3),
    ('results/CausalTrace/ns3_single_r0_GSAI-ML_LLaDA-8B-Instruct/cases',
     'LLaDA-8B',       1, 0),
    ('results/CausalTrace/ns3_single_r0_Dream-org_Dream-v0-Instruct-7B/cases',
     'Dream-v0-7B',    1, 3),
]


def main():
    p = argparse.ArgumentParser(description='Paper figure: 4-model causal tracing (normAIE)')
    p.add_argument('--output', default='results/CausalTrace/plot_4model_paper_figure.png')
    p.add_argument('--title', default=None)
    args = p.parse_args()

    # Pre-compute matrices. Per-fact recovery is unbounded above (cells can
    # exceed 100%); for visual uniformity we cap colormaps at GLOBAL_VMAX=100
    # via vmax (cells above are rendered at the darkest color of their cmap).
    mats = {}
    for cdir, label, row, col0 in DEFAULT_MODELS:
        for kind in KINDS:
            mats[(row, col0, kind)] = collect_recovery_heatmap(cdir, kind)

    # Reserve a strip on the right for 3 colorbars (one per kind, shared by
    # all 4 models since vmax is uniform).
    fig, axes = plt.subplots(
        2, 6, figsize=(24, 8.5), dpi=130,
        gridspec_kw={'wspace': 0.13, 'hspace': 0.55,
                     'left': 0.045, 'right': 0.92,
                     'top': 0.90, 'bottom': 0.11},
    )

    for cdir, label, row, col0 in DEFAULT_MODELS:
        for j, kind in enumerate(KINDS):
            ax = axes[row, col0 + j]
            mat = mats[(row, col0, kind)]
            if mat is None:
                ax.set_visible(False)
                continue
            ax.imshow(
                mat, aspect='auto', cmap=KIND_CMAP[kind],
                vmin=0, vmax=GLOBAL_VMAX, origin='upper',
            )
            ax.set_title(KIND_TITLE[kind], fontsize=18)
            ax.set_yticks(range(6))
            # Y-tick labels only on the very first column of the whole figure.
            if col0 == 0 and j == 0:
                ax.set_yticklabels(ROW_LABELS, fontsize=17)
            else:
                ax.set_yticklabels([])
            ax.set_xlabel(KIND_XLABEL[kind], fontsize=15)
            ax.tick_params(axis='x', labelsize=14)
            # Subtle row separators (between subj group / context group / answer)
            ax.axhline(2.5, color='black', linewidth=0.3, alpha=0.3)
            ax.axhline(4.5, color='black', linewidth=0.3, alpha=0.3)

    # Per-model group titles, centered above the 3-panel cluster of each model.
    # Use axes positions to find the horizontal center of each model group.
    fig.canvas.draw()  # ensure axes positions are computed
    for cdir, label, row, col0 in DEFAULT_MODELS:
        ax_left = axes[row, col0].get_position()
        ax_right = axes[row, col0 + 2].get_position()
        x_center = (ax_left.x0 + ax_right.x1) / 2
        # Place text slightly above the panel-title line of this row.
        y_top = ax_left.y1 + 0.045
        fig.text(x_center, y_top, label,
                 ha='center', va='bottom',
                 fontsize=21, fontweight='bold')

    # Subtle vertical separator between the left (col 0-2) and right
    # (col 3-5) model groups — visually marks the AR/MDM pair boundary.
    left_group_right = axes[0, 2].get_position().x1
    right_group_left = axes[0, 3].get_position().x0
    sep_x = (left_group_right + right_group_left) / 2
    # Span from just below the suptitle to just above the bottom margin.
    top_y = axes[0, 0].get_position().y1 + 0.07
    bot_y = axes[1, 0].get_position().y0 - 0.04
    fig.add_artist(plt.Line2D(
        [sep_x, sep_x], [bot_y, top_y],
        color='black', linewidth=0.6, alpha=0.35,
        transform=fig.transFigure,
    ))

    # Single set of colorbars on the right edge: one per kind, stacked
    # vertically. Since all panels share vmax=GLOBAL_VMAX, three colorbars
    # cover the entire figure (4 models × 3 kinds = 12 panels).
    top_y_cb = axes[0, 0].get_position().y1
    bot_y_cb = axes[1, 0].get_position().y0
    gap = 0.02
    each_h = (top_y_cb - bot_y_cb - 2 * gap) / 3
    cbar_left = 0.935
    cbar_w = 0.012
    for i, kind in enumerate(KINDS):
        y0 = top_y_cb - (i + 1) * each_h - i * gap
        cax = fig.add_axes([cbar_left, y0, cbar_w, each_h])
        sm = mpl.cm.ScalarMappable(
            cmap=KIND_CMAP[kind],
            norm=mpl.colors.Normalize(vmin=0, vmax=GLOBAL_VMAX),
        )
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([0, 50, 100])
        cb.set_ticklabels(['0', '50', '100'])
        cb.ax.tick_params(labelsize=13)
        cb.set_label(KIND_SHORT[kind], fontsize=14, labelpad=6)

    if args.title:
        fig.suptitle(args.title, fontsize=13, y=0.995)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(args.output, bbox_inches='tight')
    print(f'saved {args.output}')
    # Also save a vector PDF alongside (same basename) for paper inclusion.
    base, _ = os.path.splitext(args.output)
    pdf_path = base + '.pdf'
    plt.savefig(pdf_path, bbox_inches='tight')
    print(f'saved {pdf_path}')


if __name__ == '__main__':
    main()
