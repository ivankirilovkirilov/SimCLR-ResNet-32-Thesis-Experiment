from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / 'models'
STATE_PATH = MODELS_DIR / 'pipeline_state.json'
RAW_OUTPUT_PATH = MODELS_DIR / 'multi_seed_raw_results.csv'
SUMMARY_CSV_PATH = MODELS_DIR / 'multi_seed_summary.csv'
SUMMARY_JSON_PATH = MODELS_DIR / 'multi_seed_summary.json'
THESIS_REPORT_JSON_PATH = MODELS_DIR / 'thesis_consistency_report.json'
THESIS_REPORT_TXT_PATH = MODELS_DIR / 'thesis_consistency_report.txt'

TRAIN_SIZES = [500, 1000, 5000, 10000]
AUG_LEVELS = ['low', 'medium', 'high']
MODE_LABELS = {
    'frozen': 'Fine-tune frozen encoder',
    'encoder_finetune_frozen_cls': 'Fine-tune',
    'finetune': 'Baseline',
}
MODE_PRIORITY = {
    'encoder_finetune_frozen_cls': 3,
    'frozen': 2,
    'finetune': 1,
}
EXPECTED_CLASSIFIER_RUNS = len(TRAIN_SIZES) * len(AUG_LEVELS) * len(MODE_LABELS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Aggregate one or more pipeline_state snapshots into multi-seed summary statistics.'
    )
    parser.add_argument(
        '--state-paths',
        nargs='*',
        default=[str(STATE_PATH)],
        help='One or more pipeline_state.json files to aggregate. Defaults to the current workspace state.',
    )
    parser.add_argument(
        '--confidence-level',
        type=float,
        default=0.95,
        help='Confidence level for interval reporting. Uses a normal approximation and defaults to 0.95.',
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default=str(MODELS_DIR),
        help='Directory where aggregate CSV/JSON/TXT outputs will be written. Defaults to the workspace models directory.',
    )
    return parser.parse_args()


def load_state(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def extract_records(state: dict, source_path: Path) -> list[dict]:
    records = []
    for mode in MODE_LABELS:
        for aug in AUG_LEVELS:
            for size in TRAIN_SIZES:
                key = f'classifier_{mode}_{aug}_{size}'
                record = state.get(key)
                if not record or not record.get('completed'):
                    continue
                training_results = record.get('training_results', {})
                records.append({
                    'source_state': str(source_path),
                    'key': key,
                    'seed': record.get('seed'),
                    'mode': record.get('mode', mode),
                    'mode_label': MODE_LABELS.get(record.get('mode', mode), record.get('mode', mode)),
                    'aug_level': record.get('aug_level', aug),
                    'dataset_size': record.get('dataset_size', size),
                    'test_accuracy': record.get('test_accuracy'),
                    'best_val_acc': training_results.get('best_val_acc'),
                    'epochs_trained': training_results.get('epochs_trained'),
                    'duration_seconds': training_results.get('duration_seconds'),
                    'seconds_per_epoch': training_results.get('mean_epoch_seconds'),
                    'model_path': record.get('model_path'),
                })
    return records


def summarize_values(values: list[float], confidence_level: float) -> dict[str, float | int]:
    clean_values = [float(value) for value in values if value is not None]
    n = len(clean_values)
    if n == 0:
        return {
            'n': 0,
            'mean': math.nan,
            'std': math.nan,
            'ci_low': math.nan,
            'ci_high': math.nan,
        }

    average = mean(clean_values)
    standard_deviation = stdev(clean_values) if n > 1 else 0.0
    # Normal approximation is sufficient for the lightweight additive support script.
    z_value = 1.96 if confidence_level >= 0.95 else 1.64
    margin = z_value * standard_deviation / math.sqrt(n) if n > 1 else 0.0
    return {
        'n': n,
        'mean': average,
        'std': standard_deviation,
        'ci_low': average - margin,
        'ci_high': average + margin,
    }


def build_summary(records: list[dict], confidence_level: float) -> tuple[list[dict], dict]:
    grouped: dict[tuple[str, str, int], list[dict]] = {}
    for record in records:
        key = (record['mode'], record['aug_level'], int(record['dataset_size']))
        grouped.setdefault(key, []).append(record)

    summary_rows = []
    summary_json = {}
    for mode in MODE_LABELS:
        for aug in AUG_LEVELS:
            for size in TRAIN_SIZES:
                key = (mode, aug, size)
                rows = grouped.get(key, [])
                if not rows:
                    continue

                acc_stats = summarize_values([row['test_accuracy'] for row in rows], confidence_level)
                val_stats = summarize_values([row['best_val_acc'] for row in rows], confidence_level)
                time_stats = summarize_values([row['duration_seconds'] for row in rows], confidence_level)
                epoch_stats = summarize_values([row['epochs_trained'] for row in rows], confidence_level)
                seeds = sorted({str(row['seed']) for row in rows if row['seed'] is not None})
                summary_key = f'{mode}_{aug}_{size}'

                entry = {
                    'mode': mode,
                    'mode_label': MODE_LABELS[mode],
                    'aug_level': aug,
                    'dataset_size': size,
                    'n': acc_stats['n'],
                    'seeds': seeds,
                    'mean_test_accuracy': round(acc_stats['mean'], 6),
                    'std_test_accuracy': round(acc_stats['std'], 6),
                    'ci_low_test_accuracy': round(acc_stats['ci_low'], 6),
                    'ci_high_test_accuracy': round(acc_stats['ci_high'], 6),
                    'mean_best_val_acc': round(val_stats['mean'], 6),
                    'std_best_val_acc': round(val_stats['std'], 6),
                    'mean_duration_seconds': round(time_stats['mean'], 6),
                    'std_duration_seconds': round(time_stats['std'], 6),
                    'mean_epochs_trained': round(epoch_stats['mean'], 6),
                    'std_epochs_trained': round(epoch_stats['std'], 6),
                }
                summary_rows.append(entry)
                summary_json[summary_key] = entry

    return summary_rows, summary_json


def build_output_paths(output_dir: Path | str | None = None) -> dict[str, Path]:
    target_dir = Path(output_dir) if output_dir is not None else MODELS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    return {
        'raw_records': target_dir / RAW_OUTPUT_PATH.name,
        'summary_csv': target_dir / SUMMARY_CSV_PATH.name,
        'summary_json': target_dir / SUMMARY_JSON_PATH.name,
        'thesis_report_json': target_dir / THESIS_REPORT_JSON_PATH.name,
        'thesis_report_txt': target_dir / THESIS_REPORT_TXT_PATH.name,
    }


def _completed_classifier_items(state: dict) -> list[tuple[str, dict]]:
    return [
        (key, value)
        for key, value in state.items()
        if key.startswith('classifier_') and isinstance(value, dict) and value.get('completed')
    ]


def _detect_mode_from_key(key: str, record: dict) -> str | None:
    if record.get('mode') in MODE_LABELS:
        return record['mode']
    for mode in MODE_LABELS:
        if key.startswith(f'classifier_{mode}_'):
            return mode
    return None


def extract_state_metadata(state: dict, source_path: Path) -> dict:
    step1 = state.get('step1_initial_weights', {})
    step2 = state.get('step2_simclr_training', {})
    classifier_items = _completed_classifier_items(state)

    classifier_lrs = sorted({record.get('lr') for _, record in classifier_items if record.get('lr') is not None})
    classifier_epochs = sorted({record.get('epochs_config') for _, record in classifier_items if record.get('epochs_config') is not None})
    classifier_seeds = sorted({record.get('seed') for _, record in classifier_items if record.get('seed') is not None}, key=str)
    observed_modes = sorted({
        mode for key, record in classifier_items
        for mode in [_detect_mode_from_key(key, record)]
        if mode is not None
    })
    observed_augs = sorted({record.get('aug_level') for _, record in classifier_items if record.get('aug_level') in AUG_LEVELS})
    observed_sizes = sorted({int(record.get('dataset_size')) for _, record in classifier_items if record.get('dataset_size') is not None})

    signature = {
        'step1_projection_dim': step1.get('projection_dim'),
        'step1_hidden_dim': step1.get('hidden_dim'),
        'simclr_lr': step2.get('lr'),
        'simclr_epochs': step2.get('epochs_config'),
        'simclr_temperature': step2.get('temperature'),
        'simclr_projection_dim': step2.get('projection_dim'),
        'simclr_hidden_dim': step2.get('hidden_dim'),
        'simclr_batch_size': step2.get('batch_size'),
        'classifier_lrs': classifier_lrs,
        'classifier_epochs': classifier_epochs,
        'observed_modes': observed_modes,
        'observed_aug_levels': observed_augs,
        'observed_dataset_sizes': observed_sizes,
    }
    return {
        'source_state': str(source_path),
        'seed': step2.get('seed', step1.get('seed')),
        'classifier_seeds': classifier_seeds,
        'completed_classifier_count': len(classifier_items),
        'expected_classifier_count': EXPECTED_CLASSIFIER_RUNS,
        'signature': signature,
    }


def validate_state_compatibility(states_by_path: dict[Path, dict]) -> dict:
    issues = []
    per_state = {}
    reference_signature = None

    for path, state in states_by_path.items():
        metadata = extract_state_metadata(state, path)
        per_state[str(path)] = metadata
        if metadata['completed_classifier_count'] != EXPECTED_CLASSIFIER_RUNS:
            issues.append(
                f'{path}: expected {EXPECTED_CLASSIFIER_RUNS} completed classifier runs, '
                f'found {metadata["completed_classifier_count"]}.'
            )

        classifier_seeds = metadata['classifier_seeds']
        if len(classifier_seeds) != 1:
            issues.append(f'{path}: expected exactly one classifier seed, found {classifier_seeds or "none"}.')
        elif metadata['seed'] is not None and classifier_seeds[0] != metadata['seed']:
            issues.append(
                f'{path}: step-level seed {metadata["seed"]} does not match classifier seed {classifier_seeds[0]}.'
            )

        signature = metadata['signature']
        if reference_signature is None:
            reference_signature = signature
            continue

        differing_keys = [key for key, value in signature.items() if value != reference_signature.get(key)]
        if differing_keys:
            issues.append(f'{path}: configuration differs from the reference state for {", ".join(differing_keys)}.')

    return {
        'passed': not issues,
        'issues': issues,
        'reference_signature': reference_signature or {},
        'per_state': per_state,
    }


def _record_sort_key(record: dict) -> tuple[float, float, int]:
    test_accuracy = float(record['test_accuracy']) if record.get('test_accuracy') is not None else float('-inf')
    best_val_acc = float(record['best_val_acc']) if record.get('best_val_acc') is not None else float('-inf')
    return (
        test_accuracy,
        best_val_acc,
        MODE_PRIORITY.get(record.get('mode'), 0),
    )


def _best_record(records: list[dict]) -> dict | None:
    usable_records = [record for record in records if record.get('test_accuracy') is not None]
    if not usable_records:
        return None
    return max(usable_records, key=_record_sort_key)


def build_thesis_consistency_report(records: list[dict], states_by_path: dict[Path, dict]) -> dict:
    compatibility = validate_state_compatibility(states_by_path)
    distinct_seeds = sorted({record['seed'] for record in records if record.get('seed') is not None}, key=str)
    claims = {}

    overall_mode_details = []
    for seed in distinct_seeds:
        seed_records = [record for record in records if record.get('seed') == seed]
        mode_means = {}
        for mode in MODE_LABELS:
            values = [float(record['test_accuracy']) for record in seed_records if record.get('mode') == mode and record.get('test_accuracy') is not None]
            if values:
                mode_means[mode] = round(mean(values), 6)
        passed = (
            all(mode in mode_means for mode in MODE_LABELS)
            and mode_means['encoder_finetune_frozen_cls'] > mode_means['frozen'] > mode_means['finetune']
        )
        overall_mode_details.append({
            'seed': seed,
            'mode_means': mode_means,
            'passed': passed,
            'message': (
                'Mode means satisfy warm-started > frozen > initialization.'
                if passed else
                'Mode means do not satisfy warm-started > frozen > initialization.'
            ),
        })
    claims['overall_mode_ranking'] = {
        'required': True,
        'passed': bool(overall_mode_details) and all(detail['passed'] for detail in overall_mode_details),
        'passed_checks': sum(1 for detail in overall_mode_details if detail['passed']),
        'total_checks': len(overall_mode_details),
        'details': overall_mode_details,
    }

    pretraining_details = []
    warm_start_details = []
    for seed in distinct_seeds:
        seed_records = [record for record in records if record.get('seed') == seed]
        for size in TRAIN_SIZES:
            size_records = [record for record in seed_records if int(record['dataset_size']) == size]
            best_pretrained = _best_record([
                record for record in size_records
                if record.get('mode') in {'frozen', 'encoder_finetune_frozen_cls'}
            ])
            best_warm_start = _best_record([
                record for record in size_records
                if record.get('mode') == 'encoder_finetune_frozen_cls'
            ])
            best_initialization = _best_record([
                record for record in size_records
                if record.get('mode') == 'finetune'
            ])

            pretraining_passed = (
                best_pretrained is not None
                and best_initialization is not None
                and float(best_pretrained['test_accuracy']) > float(best_initialization['test_accuracy'])
            )
            warm_start_passed = (
                best_warm_start is not None
                and best_initialization is not None
                and float(best_warm_start['test_accuracy']) > float(best_initialization['test_accuracy'])
            )

            pretraining_details.append({
                'seed': seed,
                'dataset_size': size,
                'best_pretrained': best_pretrained,
                'best_initialization': best_initialization,
                'passed': pretraining_passed,
                'message': (
                    'The best pretrained condition exceeds the best initialization baseline.'
                    if pretraining_passed else
                    'The best pretrained condition does not exceed the best initialization baseline.'
                ),
            })
            warm_start_details.append({
                'seed': seed,
                'dataset_size': size,
                'best_warm_start': best_warm_start,
                'best_initialization': best_initialization,
                'passed': warm_start_passed,
                'message': (
                    'The best warm-started condition exceeds the best initialization baseline.'
                    if warm_start_passed else
                    'The best warm-started condition does not exceed the best initialization baseline.'
                ),
            })

    claims['pretraining_beats_initialization_by_budget'] = {
        'required': True,
        'passed': bool(pretraining_details) and all(detail['passed'] for detail in pretraining_details),
        'passed_checks': sum(1 for detail in pretraining_details if detail['passed']),
        'total_checks': len(pretraining_details),
        'details': pretraining_details,
    }
    claims['warm_start_beats_initialization_by_budget'] = {
        'required': True,
        'passed': bool(warm_start_details) and all(detail['passed'] for detail in warm_start_details),
        'passed_checks': sum(1 for detail in warm_start_details if detail['passed']),
        'total_checks': len(warm_start_details),
        'details': warm_start_details,
    }

    winner_stability_details = []
    for aug in AUG_LEVELS:
        for size in TRAIN_SIZES:
            winners_by_seed = {}
            for seed in distinct_seeds:
                condition_records = [
                    record for record in records
                    if record.get('seed') == seed and record.get('aug_level') == aug and int(record['dataset_size']) == size
                ]
                winner = _best_record(condition_records)
                winners_by_seed[str(seed)] = winner['mode'] if winner else None
            distinct_winners = {winner for winner in winners_by_seed.values() if winner is not None}
            passed = len(distinct_winners) == 1 and None not in winners_by_seed.values()
            winner_stability_details.append({
                'aug_level': aug,
                'dataset_size': size,
                'winners_by_seed': winners_by_seed,
                'passed': passed,
                'message': (
                    'All seeds agree on the winning training mode for this condition.'
                    if passed else
                    'Winning training mode changes across seeds for this condition.'
                ),
            })
    claims['winner_stability_by_condition'] = {
        'required': False,
        'passed': bool(winner_stability_details) and all(detail['passed'] for detail in winner_stability_details),
        'passed_checks': sum(1 for detail in winner_stability_details if detail['passed']),
        'total_checks': len(winner_stability_details),
        'details': winner_stability_details,
    }

    required_claim_keys = [
        'overall_mode_ranking',
        'pretraining_beats_initialization_by_budget',
        'warm_start_beats_initialization_by_budget',
    ]
    overall_thesis_supported = compatibility['passed'] and all(claims[key]['passed'] for key in required_claim_keys)
    return {
        'distinct_seeds': distinct_seeds,
        'compatibility': compatibility,
        'claims': claims,
        'required_claim_keys': required_claim_keys,
        'overall_thesis_supported': overall_thesis_supported,
    }


def format_thesis_consistency_report(report: dict) -> str:
    lines = [
        'Multi-seed thesis consistency report',
        f"Seeds: {', '.join(str(seed) for seed in report['distinct_seeds']) if report['distinct_seeds'] else 'none'}",
        '',
    ]

    compatibility = report['compatibility']
    lines.append(f"Configuration compatibility: {'PASS' if compatibility['passed'] else 'FAIL'}")
    if compatibility['issues']:
        for issue in compatibility['issues']:
            lines.append(f'- {issue}')
    else:
        lines.append('- All state files share the same training configuration signature and expected condition count.')
    lines.append('')

    section_titles = {
        'overall_mode_ranking': 'Overall mode ranking by seed',
        'pretraining_beats_initialization_by_budget': 'Pretraining beats initialization by label budget',
        'warm_start_beats_initialization_by_budget': 'Warm-start beats initialization by label budget',
        'winner_stability_by_condition': 'Winner stability by augmentation and label budget',
    }
    for key, title in section_titles.items():
        claim = report['claims'][key]
        requirement = 'required' if claim['required'] else 'informative'
        lines.append(
            f"{title}: {'PASS' if claim['passed'] else 'FAIL'} "
            f"({claim['passed_checks']}/{claim['total_checks']} checks, {requirement})"
        )
        failing_details = [detail for detail in claim['details'] if not detail.get('passed')]
        if not failing_details:
            lines.append('- No failing conditions.')
        elif key == 'winner_stability_by_condition':
            for detail in failing_details:
                lines.append(
                    f"- aug={detail['aug_level']} size={detail['dataset_size']}: winners={detail['winners_by_seed']}"
                )
        else:
            for detail in failing_details:
                lines.append(
                    f"- seed={detail['seed']} size={detail['dataset_size']}: {detail['message']}"
                )
        lines.append('')

    lines.append(
        f"Overall thesis support across all required checks: {'PASS' if report['overall_thesis_supported'] else 'FAIL'}"
    )
    return '\n'.join(lines).strip() + '\n'


def write_raw_records(records: list[dict], output_path: Path = RAW_OUTPUT_PATH) -> Path:
    fieldnames = [
        'source_state',
        'key',
        'seed',
        'mode',
        'mode_label',
        'aug_level',
        'dataset_size',
        'test_accuracy',
        'best_val_acc',
        'epochs_trained',
        'duration_seconds',
        'seconds_per_epoch',
        'model_path',
    ]
    with output_path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
    return output_path


def write_summary(
    summary_rows: list[dict],
    summary_json: dict,
    csv_path: Path = SUMMARY_CSV_PATH,
    json_path: Path = SUMMARY_JSON_PATH,
) -> tuple[Path, Path]:
    if summary_rows:
        fieldnames = list(summary_rows[0].keys())
        with csv_path.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary_rows)
    else:
        csv_path.write_text('', encoding='utf-8')

    json_path.write_text(json.dumps(summary_json, indent=2), encoding='utf-8')
    return csv_path, json_path


def write_thesis_consistency_report(report: dict, json_path: Path, txt_path: Path) -> tuple[Path, Path]:
    json_path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    txt_path.write_text(format_thesis_consistency_report(report), encoding='utf-8')
    return json_path, txt_path


def aggregate_state_paths(
    state_paths: list[str | Path],
    confidence_level: float = 0.95,
    output_dir: Path | str | None = None,
) -> dict:
    resolved_state_paths = [Path(path) for path in state_paths]
    states_by_path = {}
    records = []
    for path in resolved_state_paths:
        if not path.exists():
            raise FileNotFoundError(f'Missing pipeline state file: {path}')
        state = load_state(path)
        states_by_path[path] = state
        records.extend(extract_records(state, path))

    if not records:
        raise RuntimeError('No completed classifier records were found in the provided state files.')

    summary_rows, summary_json = build_summary(records, confidence_level)
    output_paths = build_output_paths(output_dir)
    write_raw_records(records, output_paths['raw_records'])
    write_summary(summary_rows, summary_json, output_paths['summary_csv'], output_paths['summary_json'])

    thesis_consistency = build_thesis_consistency_report(records, states_by_path)
    write_thesis_consistency_report(
        thesis_consistency,
        output_paths['thesis_report_json'],
        output_paths['thesis_report_txt'],
    )

    return {
        'records': records,
        'summary_rows': summary_rows,
        'summary_json': summary_json,
        'thesis_consistency': thesis_consistency,
        'output_paths': {key: str(path) for key, path in output_paths.items()},
    }


def main() -> None:
    args = parse_args()
    result = aggregate_state_paths(
        args.state_paths,
        confidence_level=args.confidence_level,
        output_dir=args.output_dir,
    )

    distinct_seeds = sorted({str(record['seed']) for record in result['records'] if record['seed'] is not None})
    print(f'Aggregated {len(result["records"])} raw classifier rows from {len(args.state_paths)} state file(s).')
    print(f'Distinct seeds observed: {", ".join(distinct_seeds) if distinct_seeds else "none"}')
    print(f'Wrote raw records to: {result["output_paths"]["raw_records"]}')
    print(f'Wrote grouped summary CSV to: {result["output_paths"]["summary_csv"]}')
    print(f'Wrote grouped summary JSON to: {result["output_paths"]["summary_json"]}')
    print(f'Wrote thesis consistency JSON to: {result["output_paths"]["thesis_report_json"]}')
    print(f'Wrote thesis consistency text report to: {result["output_paths"]["thesis_report_txt"]}')
    if all(entry['n'] <= 1 for entry in result['summary_rows']):
        print('Note: every condition currently has n=1, so confidence intervals are degenerate until additional seeds are run.')


if __name__ == '__main__':
    main()