#!/usr/bin/env python3
"""
Plotting script for Reproduction II: Deep Sensory Networks

Reads evaluation outputs from ~/data/lpl/{dataset}/ and generates:
- fig3b_deepnet_final_layer_readout.pdf: Final-layer linear readout accuracy bar chart
- fig3c_deepnet_readout_vs_depth.pdf: Layer-wise linear readout accuracy

Usage:
    python plot_deepnet_repro.py --dataset cifar10 --num_seeds 4
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import yaml
import os
import argparse
from pathlib import Path


def load_results(logdir, paths, num_runs):
    """Load results from yaml files for all conditions."""
    accs = {}
    dims = {}
    
    for key in paths:
        accs[key] = []
        dims[key] = []
        
        model_descr = 'lpl_end-to-end' if 'e2e' in key else 'lpl'
        
        for i in range(num_runs):
            path = os.path.join(logdir, paths[key] + str(i + 1))
            results_file = os.path.join(path, 'results.yaml')
            
            if not os.path.exists(results_file):
                print(f"[WARNING] Results file not found: {results_file}")
                continue
                
            try:
                with open(results_file, 'r') as f:
                    results = yaml.load(f, Loader=yaml.FullLoader)
                
                if model_descr not in results:
                    print(f"[WARNING] Model descriptor '{model_descr}' not found in {results_file}")
                    continue
                    
                accs[key].append(results[model_descr]['acc'])
                dims[key].append(results[model_descr]['pr'])
            except Exception as e:
                print(f"[WARNING] Error loading {results_file}: {e}")
                continue
        
        if len(accs[key]) > 0:
            accs[key] = np.array(accs[key])
            dims[key] = np.array(dims[key])
        else:
            print(f"[WARNING] No valid results for condition: {key}")
            accs[key] = np.array([])
            dims[key] = np.array([])
    
    return accs, dims


def compute_statistics(accs, dims, paths, num_runs):
    """Compute mean and standard error for all conditions."""
    mean_accs = {}
    err_accs = {}
    mean_dims = {}
    err_dims = {}
    mean_last_layer_accs = {}
    err_last_layer_accs = {}
    
    for key in paths:
        if len(accs[key]) == 0:
            continue
            
        mean_accs[key] = np.mean(accs[key], axis=0).squeeze()
        n_samples = len(accs[key])
        err_accs[key] = np.std(accs[key], axis=0).squeeze() / np.sqrt(n_samples) if n_samples > 1 else np.zeros_like(mean_accs[key])
        mean_dims[key] = np.nan_to_num(np.mean(dims[key], axis=0).squeeze())
        err_dims[key] = np.nan_to_num(np.std(dims[key], axis=0).squeeze() / np.sqrt(n_samples)) if n_samples > 1 else np.zeros_like(mean_dims[key])
        
        # Last layer statistics
        if hasattr(mean_accs[key], '__len__'):
            mean_last_layer_accs[key] = mean_accs[key][-1].item() if hasattr(mean_accs[key][-1], 'item') else mean_accs[key][-1]
            err_last_layer_accs[key] = err_accs[key][-1].item() if hasattr(err_accs[key][-1], 'item') else err_accs[key][-1]
        else:
            mean_last_layer_accs[key] = mean_accs[key]
            err_last_layer_accs[key] = err_accs[key]
    
    return {
        'mean_accs': mean_accs,
        'err_accs': err_accs,
        'mean_dims': mean_dims,
        'err_dims': err_dims,
        'mean_last_layer_accs': mean_last_layer_accs,
        'err_last_layer_accs': err_last_layer_accs
    }


def plot_final_layer_readout(stats, output_path, pixel_readout_acc=0.32):
    """Generate bar chart of final-layer linear readout accuracy."""
    plt.figure(figsize=(3.5, 2.5), dpi=300)
    
    conditions = ['lpl', 'pred_off', 'hebb_off', 'decorr_off']
    labels = ['LPL', 'Pred. off', 'Hebb off', 'Decorr. off']
    colors = ['#EE7733', '#BBBBBB', '#BBBBBB', '#BBBBBB']
    
    x_pos = np.arange(len(conditions))
    bar_width = 0.6
    
    values = []
    errors = []
    actual_labels = []
    actual_colors = []
    
    for i, cond in enumerate(conditions):
        if cond in stats['mean_last_layer_accs']:
            values.append(stats['mean_last_layer_accs'][cond])
            errors.append(stats['err_last_layer_accs'][cond])
            actual_labels.append(labels[i])
            actual_colors.append(colors[i])
    
    if len(values) == 0:
        print("[WARNING] No data available for final layer plot")
        plt.close()
        return False
    
    x_actual = np.arange(len(values))
    bars = plt.bar(x_actual, values, width=bar_width, color=actual_colors, 
                   yerr=errors, capsize=4, edgecolor='black', linewidth=0.5)
    
    plt.axhline(y=0.1, color='k', linewidth=0.8, linestyle=':', label='Chance')
    plt.axhline(y=pixel_readout_acc, color='k', linestyle='--', linewidth=0.8, label='Pixel readout')
    
    plt.xticks(x_actual, actual_labels, rotation=45, ha='right', fontsize=9)
    plt.ylabel('Linear readout accuracy', fontsize=10)
    plt.ylim(0, max(values) * 1.2 if values else 1.0)
    
    plt.legend(frameon=False, fontsize=8, loc='upper right')
    
    sns.despine()
    plt.tight_layout()
    
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"[INFO] Saved: {output_path}")
    return True


def plot_readout_vs_depth(stats, output_path, num_layers=8):
    """Generate line plot of accuracy vs layer depth."""
    plt.figure(figsize=(4, 3), dpi=300)
    
    conditions_to_plot = [
        ('lpl', 'LPL', '#EE7733', '-', '.'),
        ('lpl_shuffled', 'LPL shuffled', 'gray', ':', '.'),
        ('pred_off', 'Pred. off', '#999999', '-', 's'),
        ('hebb_off', 'Hebb off', '#999999', ':', 'd'),
        ('decorr_off', 'Decorr. off', '#BBBBBB', '-', '^'),
    ]
    
    layers = range(1, num_layers + 1)
    has_data = False
    
    for cond, label, color, linestyle, marker in conditions_to_plot:
        if cond in stats['mean_accs'] and len(stats['mean_accs'][cond]) > 0:
            mean = stats['mean_accs'][cond]
            err = stats['err_accs'][cond]
            
            # Ensure we have the right number of layers
            n_points = min(len(mean), num_layers)
            x = range(1, n_points + 1)
            
            plt.plot(x, mean[:n_points], color=color, label=label, 
                     marker=marker, linestyle=linestyle, linewidth=1.5, markersize=4)
            plt.fill_between(x, mean[:n_points] - err[:n_points], 
                           mean[:n_points] + err[:n_points], 
                           color=color, alpha=0.3)
            has_data = True
    
    if not has_data:
        print("[WARNING] No data available for depth profile plot")
        plt.close()
        return False
    
    plt.xlabel('Layer', fontsize=10)
    plt.ylabel('Linear readout accuracy', fontsize=10)
    plt.xticks(range(1, num_layers + 1))
    plt.ylim(0, 0.7)
    
    plt.legend(frameon=False, fontsize=8, loc='lower right')
    
    sns.despine()
    plt.tight_layout()
    
    plt.savefig(output_path, bbox_inches='tight', dpi=300)
    plt.close()
    
    print(f"[INFO] Saved: {output_path}")
    return True


def main():
    parser = argparse.ArgumentParser(description='Generate deep network reproduction figures')
    parser.add_argument('--dataset', type=str, default='cifar10', 
                       choices=['cifar10', 'stl10'],
                       help='Dataset to use (default: cifar10)')
    parser.add_argument('--num_seeds', type=int, default=4,
                       help='Number of random seeds/runs (default: 4)')
    parser.add_argument('--output_dir', type=str, default=None,
                       help='Output directory for figures (default: presentation/img/)')
    parser.add_argument('--log_dir', type=str, default=None,
                       help='Log directory with results (default: ~/data/lpl/{dataset})')
    args = parser.parse_args()
    
    # Set up paths
    script_dir = Path(__file__).parent.absolute()
    presentation_dir = script_dir.parent
    
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = presentation_dir / 'img'
    
    if args.log_dir:
        logdir = args.log_dir
    else:
        logdir = os.path.expanduser(f"~/data/lpl/{args.dataset}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"[INFO] Dataset: {args.dataset}")
    print(f"[INFO] Number of seeds: {args.num_seeds}")
    print(f"[INFO] Log directory: {logdir}")
    print(f"[INFO] Output directory: {output_dir}")
    
    # Define experiment paths
    paths = {
        'lpl': 'run_',
        'pred_off': 'pred_off_',
        'hebb_off': 'hebb_off_',
        'decorr_off': 'decorr_off_',
        'lpl_shuffled': 'shuffled_'
    }
    
    # Check if log directory exists
    if not os.path.exists(logdir):
        print(f"[ERROR] Log directory does not exist: {logdir}")
        print("[ERROR] Please run training first using run_deepnet_repro.sh")
        return 1
    
    # Load results
    print("\n[INFO] Loading results...")
    accs, dims = load_results(logdir, paths, args.num_seeds)
    
    # Check if we have any data
    has_any_data = any(len(accs[k]) > 0 for k in accs)
    if not has_any_data:
        print("[ERROR] No results found. Please run training and evaluation first.")
        return 1
    
    # Compute statistics
    print("[INFO] Computing statistics...")
    stats = compute_statistics(accs, dims, paths, args.num_seeds)
    
    # Generate plots
    print("\n[INFO] Generating plots...")
    
    # Figure 3b: Final layer readout accuracy
    fig3b_success = plot_final_layer_readout(
        stats, 
        output_dir / 'fig3b_deepnet_final_layer_readout.pdf'
    )
    
    # Figure 3c: Readout vs depth
    fig3c_success = plot_readout_vs_depth(
        stats,
        output_dir / 'fig3c_deepnet_readout_vs_depth.pdf'
    )
    
    if fig3b_success and fig3c_success:
        print("\n[SUCCESS] All figures generated successfully!")
        return 0
    else:
        print("\n[WARNING] Some figures could not be generated due to missing data")
        return 1


if __name__ == '__main__':
    exit(main())
