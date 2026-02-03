#!/usr/bin/env python3
"""
Dimensionality Analysis: Participation Ratio Comparison (Multi-Seed)

This script loads existing results.yaml files (run_1..run_4) and plots the 
Participation Ratio to validate the critique that "Pred. off" might have 
higher representational dimensionality than the LPL baseline.

Usage:
    python plot_dimensionality_analysis.py --log_dir presentation/results/cifar10
"""

import argparse
import yaml
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path


def load_results(results_path):
    """Load results.yaml file and return the data dict."""
    with open(results_path, 'r') as f:
        data = yaml.safe_load(f)
    return data


def get_pr_values(data):
    """Extract Participation Ratio values from results dict."""
    key = list(data.keys())[0]
    return np.array(data[key]['pr'])


def get_acc_values(data):
    """Extract accuracy values from results dict."""
    key = list(data.keys())[0]
    # acc is a list of lists
    return np.array([a[0] for a in data[key]['acc']])


def main():
    parser = argparse.ArgumentParser(description='Dimensionality Analysis for LPL')
    parser.add_argument('--log_dir', type=str, default='presentation/results/cifar10',
                        help='Directory containing experiment results')
    parser.add_argument('--output_dir', type=str, default='presentation/figures',
                        help='Directory to save output figures')
    args = parser.parse_args()

    log_dir = Path(args.log_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all conditions
    # Map Display Name -> File Prefix
    conditions = {
        'LPL': 'run_',
        'Pred. off': 'pred_off_',
        'Hebb off': 'hebb_off_',
        'Decorr. off': 'decorr_off_',
        'Shuffled': 'shuffled_'
    }

    results = {}
    
    # Store aggregated stats for plotting
    names = []
    final_prs = []
    final_pr_errs = []
    final_accs = []
    final_acc_errs = []
    
    colors = ['#2ecc71', '#e74c3c', '#3498db', '#f39c12', '#9b59b6']

    print("Loading results...")
    for name, prefix in conditions.items():
        pr_list = []
        acc_list = []
        
        # Look for seeds 1 to 4
        for seed in range(1, 5):
            results_path = log_dir / f"{prefix}{seed}" / 'results.yaml'
            if results_path.exists():
                try:
                    data = load_results(results_path)
                    pr_list.append(get_pr_values(data))
                    acc_list.append(get_acc_values(data))
                    print(f"  Loaded {name} Seed {seed}")
                except Exception as e:
                    print(f"  Error loading {results_path}: {e}")
            else:
                pass # print(f"  Missing {results_path}")

        if not pr_list:
            print(f"Warning: No data found for {name}")
            continue
            
        # Stack: (num_seeds, num_layers)
        pr_array = np.stack(pr_list)
        acc_array = np.stack(acc_list)
        
        # Store for depth plot
        results[name] = {'pr': pr_array, 'acc': acc_array}
        
        # Compute stats for final layer (bar chart)
        # Mean across seeds
        avg_pr = np.mean(pr_array[:, -1])
        # SEM across seeds
        err_pr = np.std(pr_array[:, -1]) / np.sqrt(len(pr_list))
        
        avg_acc = np.mean(acc_array[:, -1] * 100)
        err_acc = np.std(acc_array[:, -1] * 100) / np.sqrt(len(acc_list))
        
        names.append(name)
        final_prs.append(avg_pr)
        final_pr_errs.append(err_pr)
        final_accs.append(avg_acc)
        final_acc_errs.append(err_acc)

    # === Figure 1: Final Layer PR Comparison (Bar Chart with Error Bars) ===
    fig, ax = plt.subplots(figsize=(8, 5))
    
    x = np.arange(len(names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, final_prs, width, yerr=final_pr_errs, capsize=5, 
                   label='Participation Ratio', color=colors[:len(names)], alpha=0.8)
    
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, final_accs, width, yerr=final_acc_errs, capsize=5, 
                    label='Accuracy (%)', color=colors[:len(names)], alpha=0.4, hatch='//')
    
    ax.set_xlabel('Condition', fontsize=12)
    ax.set_ylabel('Participation Ratio (Dimensionality)', fontsize=12, color='black')
    ax2.set_ylabel('Final Layer Accuracy (%)', fontsize=12, color='gray')
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha='right')
    ax.set_title('Dimensionality vs Accuracy: Final Layer Comparison (N=4)', fontsize=14)
    
    # Add value labels (mean)
    for bar, val in zip(bars1, final_prs):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, f'{val:.1f}', 
                ha='center', va='bottom', fontsize=9)
    for bar, val in zip(bars2, final_accs):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2, f'{val:.1f}%', 
                 ha='center', va='bottom', fontsize=9, color='gray')
    
    fig.tight_layout()
    fig.savefig(output_dir / 'dimensionality_comparison.pdf', dpi=150, bbox_inches='tight')
    print(f"\nSaved: {output_dir / 'dimensionality_comparison.pdf'}")

    # === Figure 2: PR vs Depth (Line Plot with Shaded Error) ===
    fig2, ax3 = plt.subplots(figsize=(9, 5))
    
    markers = ['o', 's', '^', 'D', 'v']
    
    for i, name in enumerate(names):
        data = results[name]
        pr_mean = np.mean(data['pr'], axis=0)
        pr_err = np.std(data['pr'], axis=0) / np.sqrt(data['pr'].shape[0])
        
        layers = np.arange(1, len(pr_mean) + 1)
        ax3.plot(layers, pr_mean, marker=markers[i % len(markers)], label=name, 
                 linewidth=2, markersize=6, color=colors[i])
        ax3.fill_between(layers, pr_mean - pr_err, pr_mean + pr_err, color=colors[i], alpha=0.2)
    
    ax3.set_xlabel('Layer Depth', fontsize=12)
    ax3.set_ylabel('Participation Ratio', fontsize=12)
    ax3.set_title('Representational Dimensionality vs Layer Depth (N=4)', fontsize=14)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    
    fig2.tight_layout()
    fig2.savefig(output_dir / 'dimensionality_vs_depth.pdf', dpi=150, bbox_inches='tight')
    print(f"Saved: {output_dir / 'dimensionality_vs_depth.pdf'}")

    # === Print Summary Statistics ===
    print("\n" + "="*60)
    print("CRITIQUE VALIDATION: Dimensionality Analysis Summary (N=4)")
    print("="*60)
    
    if 'LPL' in results and 'Pred. off' in results:
        lpl_pr = np.mean(results['LPL']['pr'][:, -1])
        pred_off_pr = np.mean(results['Pred. off']['pr'][:, -1])
        
        lpl_acc = np.mean(results['LPL']['acc'][:, -1] * 100)
        pred_off_acc = np.mean(results['Pred. off']['acc'][:, -1] * 100)
        
        print(f"\nLPL (Baseline):")
        print(f"  Final Layer PR (Dimensionality): {lpl_pr:.2f} ± {np.std(results['LPL']['pr'][:, -1])/2:.2f}")
        print(f"  Final Layer Accuracy: {lpl_acc:.1f}%")
        
        print(f"\nPred. off (Hebbian Only):")
        print(f"  Final Layer PR (Dimensionality): {pred_off_pr:.2f} ± {np.std(results['Pred. off']['pr'][:, -1])/2:.2f}")
        print(f"  Final Layer Accuracy: {pred_off_acc:.1f}%")
        
        print(f"\nInterpretation:")
        if pred_off_pr < lpl_pr:
             print(f"  → Result Confirmed with N=4: Pred. off COLLAPSES ({pred_off_pr:.1f} < {lpl_pr:.1f})")
             print(f"  → The paper's claim of higher dimensionality implies a specific/unstable regime.")
        else:
             print(f"  → Pred. off has higher dimensionality.")

    print("="*60)


if __name__ == '__main__':
    main()
