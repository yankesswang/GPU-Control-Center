"""Run the batch-0 baseline experiments: python -m scheduler_lab [--seeds 3] [--out DIR].

Needs the API container's database (DATABASE_URL); each run uses its own throwaway schema.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from app.scheduler.timeline import summarize_timelines

from .scenarios import ARMS, SCENARIOS
from .sim import run_once


def _fmt(v, unit=''):
    if v is None:
        return '—'
    if isinstance(v, float) and unit == 'ms':
        return f'{v / 1000:.2f}s'
    if isinstance(v, float) and unit == '%':
        return f'{v * 100:.0f}%'
    return str(v)


def render_markdown(results: dict) -> str:
    lines = [
        f"# 排程基線實驗（{results['label']}）",
        '',
        f"- 實驗 ID：`{results['experiment_id']}`",
        f"- 種子：{results['seeds']}；每組同一到達序列套用所有策略。",
        '- 標示：**simulated**：排程決策用真實 `select_job_for_claim`，主機遙測與執行耗時由 `scheduler_lab/scenarios.py` 的 GPU 設定檔模擬，不是實機量測。',
        '- TTFT 為端到端（提交 → 第一個 token），完成時間為提交 → 完成。p99 在樣本少時接近最大值。',
        '',
    ]
    for scen, arms in results['scenarios'].items():
        first = next(iter(arms.values()))
        lines += [f"## {scen}", '', first['description'], '',
                  f"初始常駐：{first['initial_residency']}；SLO：e2e TTFT ≤ {first['slo_ttft_ms'] / 1000:.1f}s", '',
                  '| 策略 | n | TTFT p50 | TTFT p95 | TTFT p99 | 完成 p50 | 完成 p95 | SLO 達成 | 冷載入 | 讓位 | 失敗率 | 每台承載 | 每種子 TTFT p95 | 缺值 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for arm, r in arms.items():
            s = r['pooled']
            per_seed = ' / '.join(_fmt(x, 'ms') for x in r['per_seed_e2e_p95'])
            lines.append(
                f"| {arm} | {s['n_completed']} | {_fmt(s['e2e_ttft_ms']['p50'], 'ms')} | {_fmt(s['e2e_ttft_ms']['p95'], 'ms')} | "
                f"{_fmt(s['e2e_ttft_ms']['p99'], 'ms')} | {_fmt(s['completion_ms']['p50'], 'ms')} | {_fmt(s['completion_ms']['p95'], 'ms')} | "
                f"{_fmt(s['slo']['attainment'], '%')} | {s['cold_loads']} | {s['yields']} | {_fmt(s['failure_rate'], '%')} | "
                f"{s['jobs_per_node']} | {per_seed} | {s['missing'] or '無'} |"
            )
        lines.append('')
    return '\n'.join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--scenarios', default=','.join(SCENARIOS))
    ap.add_argument('--arms', default=','.join(ARMS))
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', default='/tmp/scheduler-lab')
    args = ap.parse_args()

    experiment_id = 'lab-' + time.strftime('%Y%m%d-%H%M%S')
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict = {'experiment_id': experiment_id, 'label': 'simulated', 'seeds': list(range(1, args.seeds + 1)), 'scenarios': {}}
    for scen_name in args.scenarios.split(','):
        for arm in args.arms.split(','):
            runs = []
            for seed in results['seeds']:
                scenario = SCENARIOS[scen_name](seed)
                started = time.monotonic()
                run = run_once(scenario, arm, seed=seed, experiment_id=experiment_id)
                runs.append(run)
                s = run['summary']
                print(f"{scen_name:28s} {arm:13s} seed={seed} n={s['n_completed']:3d} "
                      f"ttft_p95={s['e2e_ttft_ms']['p95']} slo={s['slo']['attainment']} cold={s['cold_loads']} "
                      f"yields={s['yields']} nodes={s['jobs_per_node']} unfinished={run['unfinished']} "
                      f"({time.monotonic() - started:.1f}s wall)", flush=True)
            pooled_items = [i for r in runs for i in r['items']]
            results['scenarios'].setdefault(scen_name, {})[arm] = {
                'description': scenario.description,
                'slo_ttft_ms': scenario.slo_ttft_ms,
                'initial_residency': runs[0]['initial_residency'],
                'pooled': summarize_timelines(pooled_items, slo_ttft_ms=scenario.slo_ttft_ms),
                'per_seed_e2e_p95': [r['summary']['e2e_ttft_ms']['p95'] for r in runs],
                'unfinished': sum(r['unfinished'] for r in runs),
                'runs': [{k: v for k, v in r.items() if k != 'items'} for r in runs],
            }
            (out_dir / f'{scen_name}.{arm}.items.json').write_text(json.dumps(pooled_items, ensure_ascii=False, indent=1))
    (out_dir / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=1))
    (out_dir / 'report.md').write_text(render_markdown(results))
    print(f'\nwrote {out_dir}/results.json and {out_dir}/report.md')


if __name__ == '__main__':
    main()
