"""Pure-Python MLOps monitoring, PSI, and Z-score drift computation (zero ML dependencies)."""

from __future__ import annotations

import json
import math
import statistics
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List

from django.conf import settings
from django.utils import timezone

from .models import InferenceLog

DEFAULT_MONITORED_FEATURES = [
    'Concrete_Production',
    'Average_Project_Size',
    'Inventory_Level',
    'Total_Projects',
    'Number_of_Clients',
    'Market_Growth_Percentage',
    'Supplier_Delay_Days',
    'Fuel_Price',
    'Labor_Availability',
    'Weather_Condition',
]


def load_baseline_metadata() -> Dict[str, Any]:
    """Load training baseline metadata from media/metadata.json or hf_space/metadata.json."""
    base_dir = Path(settings.BASE_DIR)
    candidates = [
        Path(settings.MEDIA_ROOT) / 'metadata.json',
        base_dir / 'hf_space' / 'metadata.json',
    ]
    for path in candidates:
        if path.exists():
            try:
                return json.loads(path.read_text(encoding='utf-8'))
            except Exception:
                continue
    return {}


def compute_psi(
    expected_proportions: List[float],
    bin_edges: List[float],
    actual_values: List[float],
    epsilon: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) using pure Python."""
    if not expected_proportions or len(bin_edges) < 2 or not actual_values:
        return 0.0

    num_bins = len(expected_proportions)
    counts = [0] * num_bins
    for val in actual_values:
        placed = False
        for i in range(num_bins):
            low = bin_edges[i]
            high = bin_edges[i + 1]
            if i == 0 and val < low:
                counts[0] += 1
                placed = True
                break
            if i == num_bins - 1 and val >= high:
                counts[num_bins - 1] += 1
                placed = True
                break
            if low <= val < high:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1

    total = float(len(actual_values))
    psi = 0.0
    for expected_p, count in zip(expected_proportions, counts):
        exp_p = max(float(expected_p), epsilon)
        act_p = max(count / total, epsilon)
        psi += (act_p - exp_p) * math.log(act_p / exp_p)
    return round(psi, 4)


def compute_z_shift(baseline_mean: float, baseline_std: float, actual_values: List[float]) -> float:
    """Compute standardized mean shift (Z-score) relative to training baseline."""
    if not actual_values or baseline_std <= 1e-9:
        return 0.0
    live_mean = statistics.mean(actual_values)
    return round((live_mean - baseline_mean) / baseline_std, 4)


def _classify_psi(psi: float) -> str:
    if psi >= 0.25:
        return 'Significant Drift'
    if psi >= 0.10:
        return 'Moderate Drift'
    return 'Stable'


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(pct * len(sorted_vals))) - 1))
    return round(sorted_vals[idx], 2)


def build_monitoring_snapshot(limit: int = 200) -> Dict[str, Any]:
    """Aggregate live inference traffic, latency, and pure-Python feature drift."""
    metadata = load_baseline_metadata()
    baselines = metadata.get('feature_baselines', {})
    monitored = metadata.get('monitored_features') or DEFAULT_MONITORED_FEATURES

    logs = list(InferenceLog.objects.all()[:limit])
    total_count = InferenceLog.objects.count()
    since_24h = timezone.now() - timedelta(hours=24)
    count_24h = InferenceLog.objects.filter(created_at__gte=since_24h).count()
    error_count = InferenceLog.objects.filter(status='error').count()

    latencies = sorted(float(log.latency_ms) for log in logs if log.latency_ms and log.latency_ms > 0)
    demands = [float(log.predicted_demand) for log in logs if log.status == 'ok']

    avg_latency = round(statistics.mean(latencies), 1) if latencies else 0.0
    p95_latency = _percentile(latencies, 0.95)
    avg_demand = round(statistics.mean(demands), 2) if demands else 0.0
    error_rate = round((error_count / total_count) * 100.0, 2) if total_count else 0.0

    drift_rows: List[Dict[str, Any]] = []
    evidently_rows: List[Dict[str, Any]] = []
    for log in logs:
        if isinstance(log.features, dict) and log.features:
            evidently_rows.append(log.features)

    alerts: List[str] = []
    max_psi = 0.0
    for feat in monitored:
        base_info = baselines.get(feat, {})
        base_mean = float(base_info.get('mean', 0.0))
        base_std = float(base_info.get('std', 0.0))
        hist = base_info.get('histogram', {})
        edges = hist.get('edges', [])
        proportions = hist.get('proportions', [])

        values: List[float] = []
        for row in evidently_rows:
            val = row.get(feat)
            if isinstance(val, (int, float)):
                values.append(float(val))

        if values and proportions and edges:
            psi = compute_psi(proportions, edges, values)
            z_shift = compute_z_shift(base_mean, base_std, values)
            live_mean = round(statistics.mean(values), 2)
            status = _classify_psi(psi)
        else:
            psi = 0.0
            z_shift = 0.0
            live_mean = None
            status = 'Awaiting Data' if not values else 'No Baseline'

        if psi > max_psi:
            max_psi = psi
        if status in ('Moderate Drift', 'Significant Drift'):
            alerts.append(f"{feat}: {status} (PSI={psi}, Z={z_shift:+.2f})")

        drift_rows.append({
            'feature': feat,
            'baseline_mean': round(base_mean, 2),
            'live_mean': live_mean,
            'sample_count': len(values),
            'psi': psi,
            'z_shift': z_shift,
            'status': status,
        })

    if not evidently_rows:
        overall_drift = 'Awaiting Traffic'
    elif max_psi >= 0.25:
        overall_drift = 'Significant Drift'
    elif max_psi >= 0.10:
        overall_drift = 'Moderate Drift'
    else:
        overall_drift = 'Healthy (No Drift)'

    recent_logs = [
        {
            'id': log.id,
            'model_version': log.model_version,
            'predicted_demand': round(float(log.predicted_demand), 2),
            'latency_ms': round(float(log.latency_ms), 1),
            'status': log.status,
            'stock_status': log.stock_status,
            'created_at': log.created_at.strftime('%Y-%m-%d %H:%M UTC'),
        }
        for log in logs[:15]
    ]

    return {
        'baseline': {
            'model_version': metadata.get('model_version', 'v1.0.0'),
            'best_model': metadata.get('best_model', 'LightGBM Regressor'),
            'trained_at': metadata.get('trained_at', 'N/A'),
            'dataset': metadata.get('dataset', {}),
            'metrics': metadata.get('metrics', {}),
            'quality_gate': metadata.get('quality_gate', {}),
            'mlflow_run_id': metadata.get('mlflow_run_id'),
        },
        'traffic': {
            'total_inferences': total_count,
            'inferences_24h': count_24h,
            'error_rate_pct': error_rate,
            'avg_latency_ms': avg_latency,
            'p95_latency_ms': p95_latency,
            'avg_predicted_demand': avg_demand,
            'active_model_version': logs[0].model_version if logs else metadata.get('model_version', 'v1.0.0'),
        },
        'overall_drift_status': overall_drift,
        'max_psi': round(max_psi, 4),
        'alerts': alerts,
        'drift_rows': drift_rows,
        'recent_logs': recent_logs,
        'evidently_rows': evidently_rows[:100],
    }
