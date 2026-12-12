"""Online inference of synthetic parent-order activity from anonymous trade signs."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass
class Day:
    signs: np.ndarray
    active: np.ndarray
    background: np.ndarray
    child: np.ndarray


def simulate(seed, schedule, blocks=16):
    """One history and its paired counterfactual on a fixed event-time grid."""
    rng = np.random.default_rng(seed)
    n = blocks * 256
    # Slow shifts in directional pressure plus short-term sign persistence.
    regime = rng.choice([-1, 1], n // 64)
    probability = 0.50 + 0.09 * np.repeat(regime, 64)
    innovations = np.where(rng.random(n) < probability, 1, -1)
    repeat = rng.random(n) < 0.18
    background = innovations.copy()
    for i in range(1, n):
        if repeat[i]:
            background[i] = background[i - 1]
    signs = background.copy()
    active = np.zeros(n, dtype=bool)
    injected = np.zeros(n, dtype=bool)
    for block in range(blocks):
        if rng.random() < 0.25:
            continue
        start = block * 256 + rng.integers(24, 112)
        duration = rng.integers(56, 121)
        participation = rng.uniform(0.22, 0.42)
        side = rng.choice([-1, 1])
        if schedule == 'uniform':
            weights = np.ones(duration)
        elif schedule == 'frontloaded':
            weights = np.linspace(1.8, 0.2, duration)
        elif schedule == 'bursty':
            # Child orders are concentrated in a handful of bursts.
            phase = rng.uniform(0, 2 * np.pi)
            weights = 1 + 0.95 * np.sin(np.arange(duration) / 3 + phase)
        else:
            raise ValueError(f'unknown schedule: {schedule}')
        child = rng.random(duration) < participation * weights
        injected[start:start + duration] = child
        signs[start + np.flatnonzero(child)] = side
        active[start:start + duration] = True
    return Day(signs, active, background, injected)


def features(signs):
    """At t, history includes the observed trade at t and no later trades."""
    signs = np.asarray(signs)
    sums = np.r_[0, signs.cumsum()]
    end = np.arange(1, len(signs) + 1)
    columns = []
    for window in (8, 24, 64):
        start = np.maximum(0, end - window)
        imbalance = (sums[end] - sums[start]) / (end - start)
        columns.append(np.abs(imbalance))
    return np.column_stack(columns)


def pool(days, field='signs'):
    return np.vstack([features(getattr(day, field)) for day in days])


def labels(days):
    return np.concatenate([day.active for day in days])


def scores(y, score):
    return {
        'prevalence': float(y.mean()),
        'average_precision': float(average_precision_score(y, score)),
        'roc_auc': float(roc_auc_score(y, score)),
    }


def early_counts(active, child, scores, background_scores, threshold):
    """Count at most once per episode, strictly before half the child volume."""
    changes = np.diff(np.r_[0, active.astype(int), 0])
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1)
    episodes = hits = control_hits = 0
    for start, end in zip(starts, ends):
        fills = child[start:end]
        quantity = np.sum(fills)
        if quantity == 0:
            continue
        # Scores arrive after the current event. At exactly half it is too late.
        eligible = 2 * np.cumsum(fills) < quantity
        hits += int(np.any(scores[start:end][eligible] >= threshold))
        control_hits += int(np.any(background_scores[start:end][eligible] >= threshold))
        episodes += 1
    return np.array([episodes, hits, control_hits])


def early_summary(batch, signal, control, threshold):
    counts = np.zeros(3, dtype=int)
    start = 0
    for day in batch:
        end = start + len(day.signs)
        counts += early_counts(day.active, day.child, signal[start:end],
                               control[start:end], threshold)
        start = end
    episodes, hits, control_hits = map(int, counts)
    return {'episodes_with_fills': episodes, 'early_hits': hits,
            'early_rate': hits / episodes, 'matched_null_hits': control_hits,
            'matched_null_rate': control_hits / episodes}


def run(seed=42):
    # Child streams separate training, threshold selection and both test sets.
    partitions = np.random.SeedSequence(seed).spawn(4)
    def days(part, count, schedules):
        return [simulate(s, schedules[i % len(schedules)])
                for i, s in enumerate(partitions[part].spawn(count))]
    train = days(0, 32, ['uniform', 'frontloaded'])
    validation = days(1, 12, ['uniform', 'frontloaded'])
    tests = {
        'held_out_days': days(2, 24, ['uniform', 'frontloaded']),
        'held_out_bursty_schedule': days(3, 24, ['bursty']),
    }
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    model.fit(pool(train), labels(train))
    predict = lambda x: model.predict_proba(x)[:, 1]
    # Calibration target is the fraction of event times falsely flagged on
    # validation days if no parent executes; ties can make the rate exceed 5%.
    validation_null = pool(validation, 'background')
    threshold = float(np.quantile(predict(validation_null), 0.95))
    baseline_threshold = float(np.quantile(validation_null[:, 1], 0.95))
    result = {'seed': seed, 'threshold': threshold, 'tests': {}}
    for split, batch in tests.items():
        x = pool(batch)
        y = labels(batch)
        prob = predict(x)
        null_x = pool(batch, 'background')
        control = predict(null_x)
        result['tests'][split] = {
            'events': len(y), 'days': len(batch),
            'logistic': scores(y, prob),
            'imbalance_24': scores(y, x[:, 1]),
            'recall_at_threshold': float(np.mean(prob[y] >= threshold)),
            'mixed_tape_inactive_flag_rate': float(np.mean(prob[~y] >= threshold)),
            'early_detection': early_summary(batch, prob, control, threshold),
            'early_imbalance_24': early_summary(batch, x[:, 1], null_x[:, 1], baseline_threshold),
            'imbalance_24_null_flag_rate': float(np.mean(null_x[:, 1] >= baseline_threshold)),
            'paired_background_flag_rate': float(np.mean(control >= threshold)),
            'paired_background_vs_original_labels': scores(y, control),
        }
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    output = json.dumps(run(args.seed), indent=2)
    if args.out:
        args.out.write_text(output + '\n')
    print(output)
