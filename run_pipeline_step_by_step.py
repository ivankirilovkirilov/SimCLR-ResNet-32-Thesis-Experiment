"""
Step-by-step executable runbook for the thesis pipeline.

This script is meant to be both documentation and an executable entry point.
Each stage prints:
  - why the step exists,
  - which artifacts it consumes,
  - which artifacts it produces.

Typical usage:
  python run_pipeline_step_by_step.py --cleanup-classifiers --skip-simclr --num-workers 6 --device cuda
  python run_pipeline_step_by_step.py --cleanup-classifiers --simclr-ckpt models/best_simclr_model_lr_0.005_epochs_400.pth

Recommended rebuild after the April 2026 fixes:
  1. Reuse the existing SimCLR checkpoint.
  2. Delete stale classifier outputs and derived summaries.
  3. Rebuild Steps 3, 3.5, 4, 5, and 6.
"""

import argparse
import os

import torch

import main_pipeline as pipeline


STEP_ORDER = ['cleanup', 'step1', 'step2', 'step3', 'step3.5', 'step4', 'step5', 'step6']


def announce(step_name: str, explanation: str) -> None:
    print('\n' + '=' * 88)
    print(step_name)
    print('-' * 88)
    print(explanation.strip())
    print('=' * 88)


def should_stop(stop_after: str | None, current_step: str) -> bool:
    return stop_after == current_step



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='Executable, documented runner for the SimCLR thesis pipeline.'
    )
    parser.add_argument('--seed', type=int, default=42,
                        help='Global random seed used across all steps.')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Optional multi-seed schedule. Each seed reruns the full pipeline in its own seed-scoped output directories.')
    parser.add_argument('--resume-seed-runs', action='store_true',
                        help='When used with --seeds, resume any existing seed-scoped runs instead of deleting and retraining them.')
    parser.add_argument('--confidence-level', type=float, default=0.95,
                        help='Confidence level for multi-seed aggregate intervals and thesis-consistency reporting.')
    parser.add_argument('--device', type=str, default=None,
                        help='Device string, e.g. cuda, cuda:0, or cpu.')
    parser.add_argument('--num-workers', type=int, default=0,
                        help='Number of DataLoader workers.')
    parser.add_argument('--batch-size', type=int, default=256,
                        help='Batch size for training and reporting passes.')
    parser.add_argument('--projection-dim', type=int, default=128,
                        help='Projection head output dimension for SimCLR.')
    parser.add_argument('--hidden-dim', type=int, default=512,
                        help='Projection head hidden dimension for SimCLR.')
    parser.add_argument('--simclr-lr', type=float, default=0.005,
                        help='Learning rate for SimCLR pretraining.')
    parser.add_argument('--simclr-epochs', type=int, default=400,
                        help='Epoch count for SimCLR pretraining.')
    parser.add_argument('--temperature', type=float, default=0.5,
                        help='NT-Xent temperature for SimCLR.')
    parser.add_argument('--cls-lr', type=float, default=0.001,
                        help='Learning rate for downstream classifier training.')
    parser.add_argument('--cls-epochs', type=int, default=100,
                        help='Epoch count for downstream classifier training.')
    parser.add_argument('--skip-simclr', action='store_true',
                        help='Reuse the trained SimCLR checkpoint from pipeline_state.json.')
    parser.add_argument('--simclr-ckpt', type=str, default=None,
                        help='Explicit SimCLR checkpoint path to use instead of retraining.')
    parser.add_argument('--cleanup-classifiers', action='store_true',
                        help='Delete all classifier checkpoints, classifier state entries, and derived reports before running.')
    parser.add_argument('--stop-after', choices=STEP_ORDER, default=None,
                        help='Run only up to a specific step and then exit cleanly.')
    return parser



def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(
        args.device if args.device else ('cuda' if torch.cuda.is_available() else 'cpu')
    )

    print(f'Repository root : {pipeline.BASE_DIR}')
    print(f'Device          : {device}')
    if args.seeds is not None:
        print(f'Seed schedule   : {args.seeds}')
        if args.stop_after is not None:
            raise ValueError('--stop-after is not supported with --seeds because the multi-seed runner executes the full pipeline per seed.')
        if args.cleanup_classifiers:
            print('cleanup-classifiers is ignored in multi-seed mode because each seed directory is deleted before retraining unless --resume-seed-runs is set.')

        announce(
            'Multi-Seed Pipeline',
            'Run the full SimCLR-to-thesis pipeline once per seed, store each run under seed-scoped models/ and diagrams/ directories, '
            'then aggregate the resulting pipeline_state files into a multi-seed summary and thesis-consistency report.'
        )
        pipeline.run_multi_seed_experiment(args, device)
        print('\nMulti-seed pipeline completed successfully.')
        return

    print(f'Seed            : {args.seed}')

    state = pipeline.load_state()

    if args.cleanup_classifiers:
        announce(
            'Cleanup',
            'This removes stale classifier checkpoints, classifier-specific resume state, and derived reports. '
            'It keeps the SimCLR checkpoint and initial weights so the downstream experiment can be rebuilt '
            'without re-running Step 2.'
        )
        removed = pipeline.cleanup_classifier_artifacts(state)
        print(f"Removed state entries : {len(removed['removed_keys'])}")
        print(f"Removed files         : {len(removed['removed_files'])}")
        state = pipeline.load_state()
        if should_stop(args.stop_after, 'cleanup'):
            return

    announce(
        'Step 1 - Initial Weights',
        'Save the random-initialized SimCLR weights. This gives the thesis a fixed initialization baseline '
        'for the later full-finetune condition.'
    )
    initial_weights_path = pipeline.step1_save_initial_weights(state, args)
    if should_stop(args.stop_after, 'step1'):
        return

    if args.simclr_ckpt:
        trained_simclr_path = args.simclr_ckpt
        announce(
            'Step 2 - SimCLR Pretraining',
            f'Skipping training and using the explicit checkpoint at: {trained_simclr_path}'
        )
    elif args.skip_simclr:
        announce(
            'Step 2 - SimCLR Pretraining',
            'Skipping SimCLR training and reusing the checkpoint recorded in pipeline_state.json. '
            'This is the recommended fast rebuild path after classifier-only fixes.'
        )
        trained_simclr_path = state.get('step2_simclr_training', {}).get('model_path')
        if not trained_simclr_path or not os.path.exists(trained_simclr_path):
            raise FileNotFoundError(
                'No reusable SimCLR checkpoint is available. Run without --skip-simclr or pass --simclr-ckpt.'
            )
    else:
        announce(
            'Step 2 - SimCLR Pretraining',
            'Train the SimCLR encoder on the combined unlabeled CIFAR-10 pool. '
            'This is the expensive stage and it writes the best self-supervised checkpoint.'
        )
        trained_simclr_path = pipeline.step2_train_simclr(state, args, device)
    if should_stop(args.stop_after, 'step2'):
        return

    announce(
        'Step 3 - Frozen Linear Evaluation',
        'Train a linear classifier on top of the pretrained encoder while keeping the encoder frozen. '
        'This isolates representation quality from end-to-end optimization.'
    )
    pipeline.step3_frozen_classifiers(state, args, device, trained_simclr_path)
    if should_stop(args.stop_after, 'step3'):
        return

    announce(
        'Step 3.5 - Warm-Started Joint Fine-Tune',
        'Initialize a full classifier model from the pretrained encoder and the Step 3 linear head, '
        'then fine-tune encoder and classifier together. This tests whether a warm-started supervised head '
        'improves end-to-end adaptation.'
    )
    pipeline.step3_5_encoder_finetune_with_frozen_classifier(state, args, device, trained_simclr_path)
    if should_stop(args.stop_after, 'step3.5'):
        return

    announce(
        'Step 4 - Full Fine-Tune from Initial Weights',
        'Train a classifier model end-to-end from the saved random initialization. '
        'This is the supervised baseline that does not reuse the pretrained encoder weights.'
    )
    pipeline.step4_finetune_classifiers(state, args, device, initial_weights_path)
    if should_stop(args.stop_after, 'step4'):
        return

    announce(
        'Step 5 - Summary Tables',
        'Aggregate all classifier runs into text and JSON summaries. '
        'These files are the compact numeric view of the experiment for thesis tables.'
    )
    pipeline.step5_comparison_table(state)
    if should_stop(args.stop_after, 'step5'):
        return

    announce(
        'Step 6 - Plots and Thesis Analyses',
        'Generate thesis-facing diagrams including the pipeline flowchart, model architecture, augmentation examples, '
        'comparison charts, confusion matrices with per-class accuracy, embedding visualizations, and k-NN analysis.'
    )
    pipeline.step6_generate_diagrams(state, args, device, trained_simclr_path)

    print('\nPipeline completed successfully.')


if __name__ == '__main__':
    main()
