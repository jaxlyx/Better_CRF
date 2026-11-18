"""Small-group activity priors from simultaneous WITHIN-ANIMAL pair statistics.

Each training observation is the vector (z_ab,z_ac,z_bc) from one recording.
Joint covariance across these three relationships defines a genuine identity
triplet factor. No cross-animal time-series alignment or comparison is used.
"""
from __future__ import annotations

import itertools

import numpy as np

from .higher_order import predictive_gaussian, student_loglikelihood, SparseClique


class ActivityGroupTemplate:
    def __init__(self, records, labels, *, exclude_groups=(), metric=1,
                 min_animals=5, null_samples=2000, seed=20261113,
                 condition_shrinkage=5., clip_score=3.):
        self.labels = list(labels)
        self.k = len(labels)
        self.metric, self.minimum = metric, min_animals
        self.condition_shrinkage, self.clip_score = condition_shrinkage, clip_score
        excluded = set(exclude_groups)
        eligible = [r for r in records if r["group_id"] not in excluded]
        self.training_animals = [r["group_id"] for r in eligible]
        if len(set(self.training_animals)) != len(self.training_animals):
            raise ValueError("Repeated animal/recording alias in activity group fit.")
        self.conditions = [r["condition"] for r in eligible]
        self.values = np.full((len(eligible), self.k, self.k), np.nan)
        self.measurement = np.full_like(self.values, np.nan)
        lookup = {name: i for i, name in enumerate(labels)}
        rng = np.random.default_rng(seed)
        null_vectors = []
        for w, record in enumerate(eligible):
            names = np.asarray(record["reference_names"], str)
            rows = np.flatnonzero(np.isin(names, labels))
            if len(set(names[rows])) != len(rows):
                raise ValueError("Activity labels must be unique within each animal.")
            ids = np.asarray([lookup[names[i]] for i in rows], int)
            a = record["arrays"]
            observed = a["values"][metric]
            quality, variance = a["quality"][metric], a["variance"][metric]
            good = (quality > 0) & np.isfinite(variance) & np.isfinite(observed)
            values = np.where(good, observed, np.nan)
            self.values[w][np.ix_(ids, ids)] = values[np.ix_(rows, rows)]
            self.measurement[w][np.ix_(ids, ids)] = variance[np.ix_(rows, rows)]
            valid_rows = np.flatnonzero(np.isfinite(values).sum(axis=1) >= 2)
            if len(valid_rows) < 3:
                continue
            for _ in range(max(5, int(np.ceil(null_samples/max(len(eligible), 1))))):
                arow, brow, crow = rng.choice(valid_rows, 3, replace=False)
                vector = values[[arow, arow, brow], [brow, crow, crow]]
                if np.isfinite(vector).all():
                    # Exchangeable background under arbitrary ROI ordering.
                    null_vectors.extend(itertools.permutations(vector.tolist()))
        background = np.asarray(null_vectors, float)
        if len(background) < 10:
            raise ValueError("Insufficient simultaneous activity triplets for background.")
        self.null_covariance = np.cov(background, rowvar=False)
        self.null = predictive_gaussian(background, self.null_covariance)
        self.cache = {}
        self.cross_animal_time_series_compared = False

    def fitted(self, identities, condition):
        key = (tuple(map(int, identities)), str(condition))
        if key in self.cache:
            return self.cache[key]
        a, b, c = identities
        if len({a, b, c}) != 3 or max(a, b, c) >= self.k:
            return None
        vectors = np.stack([self.values[:, a, b], self.values[:, a, c],
                            self.values[:, b, c]], axis=1)
        good = np.isfinite(vectors).all(axis=1)
        count = int(good.sum())
        if count < self.minimum:
            result = None
        else:
            mean, precision, logdet = predictive_gaussian(
                vectors[good], self.null_covariance)
            covariance = np.linalg.inv(precision)
            same = good & (np.asarray(self.conditions) == condition)
            n_condition = int(same.sum())
            if n_condition >= 2:
                weight = n_condition/(n_condition+self.condition_shrinkage)
                condition_mean = vectors[same].mean(axis=0)
                condition_covariance = np.cov(vectors[same], rowvar=False)
                drift = condition_mean-mean
                mean = weight*condition_mean+(1-weight)*mean
                covariance = (weight*condition_covariance+(1-weight)*covariance
                              +weight*(1-weight)*np.outer(drift, drift)
                              +.03**2*np.eye(3))
            result = (count, mean, covariance, n_condition)
        self.cache[key] = result
        return result

    def score(self, query, variance, quality, identities, condition, *, diagonal=False):
        query, variance, quality = map(np.asarray, (query, variance, quality))
        if (not np.isfinite(query).all() or not np.isfinite(variance).all()
                or np.any(quality <= 0)):
            return 0., 0
        fitted = self.fitted(identities, condition)
        if fitted is None:
            return 0., 0
        count, mean, covariance, _ = fitted
        covariance = covariance+np.diag(np.maximum(variance, 0.))
        null_mean, null_precision, _ = self.null
        null_cov = np.linalg.inv(null_precision)+np.diag(np.maximum(variance, 0.))
        if diagonal:
            covariance, null_cov = np.diag(np.diag(covariance)), np.diag(np.diag(null_cov))
        sign, logdet = np.linalg.slogdet(covariance)
        null_sign, null_logdet = np.linalg.slogdet(null_cov)
        if sign <= 0 or null_sign <= 0:
            raise AssertionError("Activity clique covariance not positive definite.")
        value = (student_loglikelihood(query, mean, np.linalg.inv(covariance), logdet)
                 -student_loglikelihood(query, null_mean, np.linalg.inv(null_cov), null_logdet))
        reliability = count/(count+5.)*float(np.clip(np.min(quality), 0., 1.))
        return float(np.clip(value, -self.clip_score, self.clip_score)*reliability), count


def activity_query_cliques(observed, *, metric=1, maximum=40, per_node=4):
    values, variance, quality = (observed[k][metric]
                                 for k in ["values", "variance", "quality"])
    n = len(values)
    proposals = []
    # K-neighbour candidates keep topology construction independent of labels.
    score = np.where((quality > 0) & np.isfinite(variance), np.abs(values)*quality, -np.inf)
    np.fill_diagonal(score, -np.inf)
    seen = set()
    for i in range(n):
        neighbours = np.argsort(score[i])[::-1][:6]
        for a, b in itertools.combinations(neighbours, 2):
            key = tuple(sorted((i, int(a), int(b))))
            if len(set(key)) != 3 or key in seen:
                continue
            seen.add(key)
            x, y, z = key
            pair = np.array([score[x, y], score[x, z], score[y, z]])
            if np.isfinite(pair).all():
                proposals.append((float(np.mean(pair)), key))
    counts = np.zeros(n, int)
    result = []
    for value, key in sorted(proposals, key=lambda p: (-p[0], p[1])):
        if np.any(counts[list(key)] >= per_node):
            continue
        result.append(key)
        counts[list(key)] += 1
        if len(result) >= maximum:
            break
    return result, counts


def activity_group_tables(template, observed, domains, condition, *,
                          maximum=40, per_node=4, diagonal=False):
    topology, counts = activity_query_cliques(
        observed, metric=template.metric, maximum=maximum, per_node=per_node)
    cliques = []
    for key in topology:
        a, b, c = key
        values = observed["values"][template.metric, [a, a, b], [b, c, c]]
        variance = observed["variance"][template.metric, [a, a, b], [b, c, c]]
        quality = observed["quality"][template.metric, [a, a, b], [b, c, c]]
        local_domains = tuple(domains[i] for i in key)
        table = np.zeros(tuple(map(len, local_domains)))
        support = np.zeros_like(table, int)
        degree_scale = 1/max(1., float(np.prod(counts[list(key)]))**(1/3))
        for index in np.ndindex(table.shape):
            identities = [local_domains[j][state] for j, state in enumerate(index)]
            score, number = template.score(
                values, variance, quality, identities, condition, diagonal=diagonal)
            table[index], support[index] = score*degree_scale, number
        if support.any():
            cliques.append(SparseClique(np.array(key), local_domains, table,
                                        "activity_triangle", support))
    return cliques
