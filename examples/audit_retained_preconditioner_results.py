#!/usr/bin/env python3
"""Inventory retained solver evidence; do not modify historical result bundles."""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'latex_experiments/neural_results/final_validation_20261005'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files, rows, signatures, inventory = [], [], set(), []
    candidates = defaultdict(dict)
    for base in ('latex_experiments', 'latex_resume'):
        for path in sorted((ROOT/base).rglob('*.csv')):
            if OUT in path.parents:
                continue
            with path.open() as stream:
                reader = csv.DictReader(stream)
                columns = reader.fieldnames or []
                data = list(reader)
            sha = digest(path)
            fields = set(columns)
            benchmark = {'method', 'solve_mean_s', 'iterations', 'model'} <= fields
            category = ('solver_with_model' if benchmark else
                        'solver_summary' if {'method', 'solve_mean_s'} <= fields else
                        'convergence' if 'iteration' in fields and
                        ('residual' in fields or 'method' in fields) else
                        'spectral_or_other_summary')
            inventory.append({'path':str(path.relative_to(ROOT)), 'sha256':sha,
                              'rows':len(data), 'columns':columns, 'category':category,
                              'current_paper_use':False})
            if not benchmark:
                continue
            issues = Counter()
            unique = sha not in signatures
            signatures.add(sha)
            for row in data:
                status = []
                teapot = 'teapot' in row.get('geometry','').lower()
                if teapot:
                    status.append('requires_solution_revalidation_after_collapsed_corner_fix')
                if row.get('converged') not in ('1','true','True'):
                    status.append('not_converged')
                try:
                    if not math.isfinite(float(row['solve_mean_s'])) or float(row['solve_mean_s']) <= 0:
                        status.append('invalid_timing')
                    if float(row.get('final_residual','inf')) > float(row.get('tolerance','1e-8')):
                        status.append('residual_above_tolerance')
                except ValueError:
                    status.append('invalid_number')
                model = Path(row['model'])
                if not model.is_absolute():
                    model = ROOT/model
                if not model.is_file():
                    status.append('missing_model_at_recorded_path')
                if row.get('global_spectral_correction_method') in ('exact','randomized'):
                    status.append('dense_global_diagnostic_or_obsolete_construction')
                if 'spectral_correction_rank' not in row:
                    status.append('legacy_schema_incomplete_protocol')
                issues.update(status)
                if unique:
                    rows.append({'file':str(path.relative_to(ROOT)), 'label':row.get('benchmark_label',''),
                                 'method':row['method'], 'status':status or ['historical_requires_fresh_timing']})
                if (row['method'].startswith('neural') and model.is_file()
                    and row.get('converged') == '1' and row.get('degree') == '2'
                    and row.get('refinements') == '2' and row.get('split_patches','0') == '0'
                    and row.get('neural_transfer','native') == 'native'):
                    domain = 'teapot' if teapot else 'yeti' if 'yeti' in row.get('geometry','') else None
                    if domain:
                        item = {'model':str(model),'historical_best_s':float(row['solve_mean_s']),
                                'source':str(path.relative_to(ROOT))}
                        old = candidates[domain].get(str(model))
                        if old is None or item['historical_best_s'] < old['historical_best_s']:
                            candidates[domain][str(model)] = item
            files.append({'path':str(path.relative_to(ROOT)), 'sha256':sha,
                          'rows':len(data),'duplicate_content':not unique,'issues':dict(issues)})
    model_checks = []
    for path in sorted((ROOT/'latex_experiments').rglob('manifest.json')):
        if OUT in path.parents:
            continue
        obj = json.loads(path.read_text())
        if isinstance(obj.get('models'),dict):
            for name, expected in obj['models'].items():
                if not isinstance(expected,str) or len(expected)!=64:
                    continue
                model = Path(name)
                if not model.is_absolute(): model = ROOT/model
                model_checks.append({'manifest':str(path.relative_to(ROOT)),'model':name,
                                     'exists':model.is_file(),
                                     'hash_matches':model.is_file() and digest(model)==expected,
                                     'external_data_covered_by_manifest':str(model)+'.data' in obj['models']})
    report = {'files':files,'unique_rows':rows,'model_hash_checks':model_checks,
              'csv_inventory':inventory,
              'candidates':{k:sorted(v.values(),key=lambda x:x['historical_best_s']) for k,v in candidates.items()},
              'timing_policy':'Old times with different threads, caches, or solver versions are not ranked as comparable measurements.',
              'correctness_fix':'Retain distinct local corner constraints even if they share a global primal index.'}
    (OUT/'historical_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(f'{len(files)} benchmark CSVs; {len(signatures)} distinct contents; {len(rows)} unique rows; {len(model_checks)} model hash checks')
    print('All retained CSVs:', len(inventory), dict(Counter(x['category'] for x in inventory)))
    for domain, values in report['candidates'].items():
        print(domain,len(values),'retained native checkpoints')


if __name__ == '__main__': main()
