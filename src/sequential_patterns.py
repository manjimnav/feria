"""TSL -> SHAP -> temporally ordered pattern mining for SAGRA.

Sequence semantics: one sequence per forecast origin; one itemset per observed day,
ordered oldest to newest. Items are ``variable t-lag=low/high`` states, preserving
the exact lag relative to the forecast origin. Patterns contain
at most one item from any day and therefore express strict temporal order without
inventing an ordering among simultaneous measurements. Gaps are allowed and bounded.
Discretization thresholds must be fitted on training inputs. Pattern discovery uses
validation sequences; final support/confidence and SHAP relevance use test sequences.
"""
from collections import defaultdict
import heapq

import numpy as np
import pandas as pd


def shap_filter(tsl_selected, shap_values, cumulative_importance=.9,
                minimum_mean_absolute=0.0):
    """Keep TSL survivors accounting for a cumulative share of supplied SHAP."""
    selected = np.asarray(sorted(set(tsl_selected)), dtype=int)
    if not 0 < cumulative_importance <= 1:
        raise ValueError('cumulative_importance must be in (0, 1]')
    importance = np.mean(np.abs(np.asarray(shap_values)), axis=0)
    if importance.ndim > 1:
        importance = importance.mean(axis=-1)
    candidates = selected[importance[selected] >= minimum_mean_absolute]
    ordered = candidates[np.argsort(-importance[candidates])]
    if not len(ordered):
        return ordered
    cumulative = np.cumsum(importance[ordered]) / importance[ordered].sum()
    count = np.searchsorted(cumulative, cumulative_importance) + 1
    return np.sort(ordered[:count])


def fit_binary_thresholds(training_x, feature_names):
    """One median per physical variable, pooled across its retained lags."""
    x, names = np.asarray(training_x), np.asarray(feature_names)
    variables = np.array([name.rsplit(' t-', 1)[0] for name in names])
    return {variable: float(np.median(x[:, variables == variable]))
            for variable in np.unique(variables)}


def build_sequences(x, feature_names, retained_indexes, thresholds, seq_len):
    """Return daily itemsets and the flattened index backing every event item."""
    x, names = np.asarray(x), np.asarray(feature_names)
    n_features = len(names) // seq_len
    retained = set(map(int, retained_indexes))
    sequences, index_maps = [], []
    for sample in x:
        events, mappings = [], []
        for time_index in range(seq_len):
            items, item_indexes = set(), {}
            for variable_index in range(n_features):
                index = time_index * n_features + variable_index
                if index not in retained:
                    continue
                feature_lag = names[index]
                variable = feature_lag.rsplit(' t-', 1)[0]
                state = 'high' if sample[index] > thresholds[variable] else 'low'
                item = f'{feature_lag}={state}'
                items.add(item)
                item_indexes[item] = index
            events.append(frozenset(items))
            mappings.append(item_indexes)
        sequences.append(events)
        index_maps.append(mappings)
    return sequences, index_maps


def prefixspan(sequences, minimum_support=.2, max_pattern_length=3, max_gap=7,
               maximum_patterns=2000):
    """Support-prioritized PrefixSpan with a declared candidate budget."""
    n_sequences = len(sequences)
    minimum_count = int(np.ceil(minimum_support * n_sequences))
    if maximum_patterns < 1:
        raise ValueError('maximum_patterns must be positive')

    def extensions(prefix, projections):
        occurrences = defaultdict(list)
        supporters = defaultdict(set)
        for sequence_id, start in projections:
            # A sequence may start anywhere in the lookback. ``max_gap`` only
            # constrains the distance between successive pattern events.
            stop = (len(sequences[sequence_id]) if not prefix else
                    min(len(sequences[sequence_id]), start + max_gap + 1))
            for position in range(start, stop):
                for item in sequences[sequence_id][position]:
                    occurrences[item].append((sequence_id, position + 1))
                    supporters[item].add(sequence_id)
        found = []
        for item in occurrences:
            ids = supporters[item]
            if len(ids) < minimum_count:
                continue
            pattern = prefix + (item,)
            found.append((pattern, sorted(set(occurrences[item])), ids))
        return found

    # Highest-support candidates are evaluated first. Length and lexical order
    # make ties deterministic, while a serial key keeps heap payloads opaque.
    queue, serial, patterns = [], 0, []
    initial = [(index, 0) for index in range(n_sequences)]
    for pattern, projections, ids in extensions(tuple(), initial):
        heapq.heappush(queue, (-len(ids), len(pattern), pattern, serial,
                               projections, ids))
        serial += 1
    while queue and len(patterns) < maximum_patterns:
        _, _, pattern, _, projections, ids = heapq.heappop(queue)
        patterns.append({'pattern': pattern, 'support_count': len(ids),
                         'support': len(ids) / n_sequences,
                         'supporting_samples': tuple(sorted(ids))})
        if len(pattern) >= max_pattern_length:
            continue
        for child, child_projections, child_ids in extensions(pattern, projections):
            heapq.heappush(queue, (-len(child_ids), len(child), child, serial,
                                   child_projections, child_ids))
            serial += 1
    return patterns


def _match(pattern, sequence, mappings, max_gap):
    position, indexes = 0, []
    for pattern_index, item in enumerate(pattern):
        found = False
        stop = (len(sequence) if pattern_index == 0 else
                min(len(sequence), position + max_gap + 1))
        for candidate in range(position, stop):
            if item in sequence[candidate]:
                indexes.append(mappings[candidate][item])
                position, found = candidate + 1, True
                break
        if not found:
            return None
    return indexes


def score_patterns(patterns, sequences, index_maps, outcomes, shap_values,
                   outcome_label='high', max_gap=7):
    """Attach predictive rule metrics, SHAP relevance and contradiction flags."""
    outcomes, shap_values = np.asarray(outcomes), np.asarray(shap_values)
    prevalence = np.mean(outcomes == outcome_label)
    rows = []
    for entry in patterns:
        supporters, contributions = [], []
        for sample_index, (sequence, mappings) in enumerate(zip(sequences, index_maps)):
            indexes = _match(entry['pattern'], sequence, mappings, max_gap)
            if indexes is not None:
                supporters.append(sample_index)
                contributions.append(shap_values[sample_index, indexes])
        if not supporters:
            continue
        flat = np.concatenate(contributions)
        confidence = np.mean(outcomes[supporters] == outcome_label)
        signed = float(np.mean(flat))
        rows.append({'pattern': entry['pattern'], 'length': len(entry['pattern']),
            'support': len(supporters) / len(sequences), 'support_count': len(supporters),
            'confidence': confidence, 'lift': confidence / prevalence if prevalence else np.nan,
            'mean_absolute_shap': float(np.mean(np.abs(flat))),
            'mean_signed_shap': signed, 'sum_shap': float(flat.sum()),
            'support_weighted_shap': float(len(supporters) / len(sequences) * np.mean(np.abs(flat))),
            'contradiction': (signed < 0 if outcome_label == 'high' else signed > 0),
            'outcome': outcome_label})
    result = pd.DataFrame(rows)
    if result.empty:
        return result
    maximum = result.mean_absolute_shap.max()
    normalized = result.mean_absolute_shap / maximum if maximum else 0
    # Unitless geometric balance: a pattern ranks highly only if both common and relevant.
    result['combined_score'] = np.sqrt(result.support * normalized)
    return result.sort_values(['contradiction', 'combined_score', 'confidence'],
                              ascending=[True, False, False]).reset_index(drop=True)


def validate_patterns(discovery, validation_sequences, validation_maps, outcomes,
                      shap_values, minimum_confidence=.7, max_gap=7):
    scored = []
    for outcome in ('low', 'high'):
        result = score_patterns(discovery, validation_sequences, validation_maps,
                                outcomes, shap_values, outcome, max_gap)
        if not result.empty:
            scored.append(result[result.confidence >= minimum_confidence])
    result = pd.concat(scored, ignore_index=True) if scored else pd.DataFrame()
    if not result.empty:
        maximum = result.mean_absolute_shap.max()
        normalized = result.mean_absolute_shap / maximum if maximum else 0
        result['combined_score'] = np.sqrt(result.support * normalized)
        result = result.sort_values(['contradiction', 'combined_score', 'confidence'],
                                    ascending=[True, False, False]).reset_index(drop=True)
    return result
