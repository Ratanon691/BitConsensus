"""
Does Symmetric Noise Subtraction recover the threshold a supervised method would choose?

Section 3.4.1 derives the initial geometric threshold without labels: the noise mean is anchored at
D/2 by quasi-orthogonality, the right tail is assumed pure noise and mirrored across the anchor to
reconstruct the full noise curve, that curve is subtracted from the observed mixture, and the
threshold is placed midway between the recovered signal mean and the noise mean. Nothing in the
thesis yet shows that this lands where a labelled method would put it.

This compares the unsupervised threshold against a supervised equal-error-rate threshold, under two
different definitions of what makes a document pair "related":

  DOMAIN  -- the two documents come from the same CQADupStack subforum. A coarse, topical notion,
             directly analogous to the news-category labels that motivated the method, and the
             closest match to what the threshold actually does during warm-up: decide whether an
             arriving document belongs with an existing cluster.
  QREL    -- the two documents are both judged relevant to the same query. A far stricter notion:
             these are near-paraphrases, so they should separate from random pairs much more
             cleanly. Reported as the tight end of the range.

Neither definition is "correct" -- relatedness is not binary -- so the two together bracket the
threshold rather than scoring it against one ground truth. The overlap coefficient is reported
alongside, because Section 3.4.1 asserts the distributions are heavily overlapped and that claim
should be visible rather than taken on faith.

The unsupervised arm is run exactly as warm-up runs it: an all-to-all Hamming matrix over an
unlabelled random sample, passed to the same `symmetry_noise_subtraction` the engine calls. Nothing
is rebuilt and no index is constructed.

usage:
  python -m scripts.ablations.validate_noise_subtraction_script \
      --data=cqa:dataset/cqadupstack/android,dataset/cqadupstack/english,dataset/cqadupstack/gaming
  python -m scripts.ablations.validate_noise_subtraction_script --data=scifact --sample=2000
  python -m scripts.ablations.validate_noise_subtraction_script --pairs=200000 --seed=1
"""
import json
import random
import sys

import torch

from src.config import D, device
from src.utils.warm_up_func import symmetry_noise_subtraction
from src.utils.bitops import hamming_weight
from scripts.eval_common import load_corpus_and_queries


def get_arg(flag, default=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(flag + "=")), default)


data_spec = get_arg("--data", "cqa:dataset/cqadupstack/android,"
                              "dataset/cqadupstack/english,dataset/cqadupstack/gaming")
corpus_size = int(get_arg("--n", "100000"))
unlabelled_sample = int(get_arg("--sample", "3000"))     # documents in the all-to-all SNS sample
pair_budget = int(get_arg("--pairs", "200000"))          # pairs drawn per labelled distribution
seed = int(get_arg("--seed", "0"))
output_path = get_arg("--out", "noise_subtraction_validation.json")

random.seed(seed)
torch.manual_seed(seed)

print(f"data={data_spec} | n={corpus_size} | SNS sample={unlabelled_sample} | "
      f"pair budget={pair_budget} | seed={seed}\n")

packed_corpus, _, query_ids, qrels, pos_to_docid = load_corpus_and_queries(data_spec, corpus_size)
packed_corpus = packed_corpus.to(device)
document_count = packed_corpus.shape[0]
print(f"corpus {tuple(packed_corpus.shape)} on {device}")

if pos_to_docid is None:
    raise SystemExit("this corpus carries no document identifiers, so neither notion can be built")

position_of_docid = {document_id: position for position, document_id in enumerate(pos_to_docid)}
domain_of_position = [document_id.split(":", 1)[0] for document_id in pos_to_docid]
domains = sorted(set(domain_of_position))
positions_by_domain = {name: [] for name in domains}
for position, name in enumerate(domain_of_position):
    positions_by_domain[name].append(position)
print(f"domains: " + ", ".join(f"{name} {len(positions_by_domain[name])}" for name in domains))


# ------------------------------------------------------------------ pair construction
def sample_pairs(pairs, budget):
    """Deduplicate, then take at most `budget` of them."""
    unique = list({(min(a, b), max(a, b)) for a, b in pairs if a != b})
    random.shuffle(unique)
    return unique[:budget]


def related_pairs_by_qrel():
    """Both documents judged relevant to the same query."""
    if not qrels:
        return []
    pairs = []
    for query_id in (query_ids or []):
        judged = qrels.get(query_id, {})
        positions = [position_of_docid[document_id]
                     for document_id, score in judged.items()
                     if score > 0 and document_id in position_of_docid]
        for first in range(len(positions)):
            for second in range(first + 1, len(positions)):
                pairs.append((positions[first], positions[second]))
    return sample_pairs(pairs, pair_budget)


def related_pairs_by_domain():
    """Both documents from the same subforum."""
    pairs = []
    per_domain = max(pair_budget // max(len(domains), 1), 1)
    for name in domains:
        members = positions_by_domain[name]
        if len(members) < 2:
            continue
        for _ in range(per_domain):
            pairs.append((random.choice(members), random.choice(members)))
    return sample_pairs(pairs, pair_budget)


def unrelated_pairs_cross_domain():
    """Documents from different subforums -- the complement of the domain notion."""
    if len(domains) < 2:
        return []
    pairs = []
    for _ in range(pair_budget * 2):
        first_domain, second_domain = random.sample(domains, 2)
        pairs.append((random.choice(positions_by_domain[first_domain]),
                      random.choice(positions_by_domain[second_domain])))
    return sample_pairs(pairs, pair_budget)


def unrelated_pairs_random():
    """Any two documents -- the complement of the qrel notion, since almost no random pair is judged."""
    pairs = [(random.randrange(document_count), random.randrange(document_count))
             for _ in range(pair_budget * 2)]
    return sample_pairs(pairs, pair_budget)


def pair_distances(pairs, block=4096):
    """Hamming distance for an explicit list of position pairs."""
    if not pairs:
        return torch.empty(0, dtype=torch.int64, device=device)
    first = torch.tensor([a for a, _ in pairs], dtype=torch.int64, device=device)
    second = torch.tensor([b for _, b in pairs], dtype=torch.int64, device=device)
    out = []
    for start in range(0, first.shape[0], block):
        left = packed_corpus[first[start:start + block]]
        right = packed_corpus[second[start:start + block]]
        out.append(hamming_weight(torch.bitwise_xor(left, right)))
    return torch.cat(out)


# ------------------------------------------------------------------ supervised reference
def histogram(distances):
    return torch.bincount(distances.to(torch.int64), minlength=D + 1).to(torch.float64)


def equal_error_threshold(related, unrelated):
    """
    Sweep every integer threshold and find where the two error rates cross, predicting "related"
    when the distance falls below the threshold.
      miss rate  = related pairs at or above the threshold
      false rate = unrelated pairs below the threshold
    """
    related_histogram = histogram(related)
    unrelated_histogram = histogram(unrelated)
    related_total = related_histogram.sum().clamp(min=1)
    unrelated_total = unrelated_histogram.sum().clamp(min=1)
    related_below = torch.cumsum(related_histogram, dim=0)
    unrelated_below = torch.cumsum(unrelated_histogram, dim=0)
    miss_rate = 1.0 - related_below / related_total
    false_rate = unrelated_below / unrelated_total
    gap = torch.abs(miss_rate - false_rate)
    threshold = int(torch.argmin(gap).item())
    return threshold, float(miss_rate[threshold]), float(false_rate[threshold])


def overlap_coefficient(related, unrelated):
    """Shared area of the two normalised distributions: 1.0 identical, 0.0 disjoint."""
    related_histogram = histogram(related)
    unrelated_histogram = histogram(unrelated)
    related_histogram /= related_histogram.sum().clamp(min=1)
    unrelated_histogram /= unrelated_histogram.sum().clamp(min=1)
    return float(torch.minimum(related_histogram, unrelated_histogram).sum())


def describe(distances):
    values = distances.to(torch.float64)
    return {"n": int(distances.numel()),
            "mean": round(float(values.mean()), 1) if distances.numel() else None,
            "std": round(float(values.std()), 1) if distances.numel() > 1 else None}


# ------------------------------------------------------------------ unsupervised arm
def all_pairs_distances(packed, budget_bytes=1 << 30):
    """
    Every pairwise distance as a flat vector, computed in row blocks.

    `all_to_all_hamming_dist_matrix` materialises an [N, N, PACKED_DIM] int64 intermediate, which is
    16 GB at N = 5000 and will not fit. The method only ever needs the distance histogram, so the
    rows are streamed instead. Self-pairs and both orderings are included, exactly as the
    all-to-all matrix includes them, so the resulting distribution is unchanged.
    """
    count, width = packed.shape
    block = max(int(budget_bytes // max(count * width * 8, 1)), 1)
    parts = []
    for start in range(0, count, block):
        rows = packed[start:start + block].unsqueeze(1)          # [b, 1, width]
        parts.append(hamming_weight(torch.bitwise_xor(rows, packed.unsqueeze(0))).flatten())
    return torch.cat(parts)


chosen = torch.randperm(document_count, generator=torch.Generator().manual_seed(seed))
chosen = chosen[:min(unlabelled_sample, document_count)].to(device)
distance_matrix = all_pairs_distances(packed_corpus[chosen])
unsupervised_threshold = symmetry_noise_subtraction(distance_matrix, D)
mixture_mean = float(distance_matrix.to(torch.float64).mean())
print(f"\nunlabelled sample: {chosen.numel()} documents, "
      f"{chosen.numel() ** 2} pairwise distances, mean {mixture_mean:.1f}")
print(f"Symmetric Noise Subtraction threshold : {unsupervised_threshold}   "
      f"(noise anchor D/2 = {D // 2})")

# ------------------------------------------------------------------ both notions
notions = [("DOMAIN (same subforum)", related_pairs_by_domain, unrelated_pairs_cross_domain),
           ("QREL (co-relevant to a query)", related_pairs_by_qrel, unrelated_pairs_random)]

# Re-derive the intermediate curves the method builds, so the figure can show mirror-and-subtract
# rather than only its output. Same arithmetic as symmetry_noise_subtraction, read-only.
mixture_histogram = torch.bincount(distance_matrix.flatten(), minlength=D + 1)
noise_right_tail = mixture_histogram[D // 2:]
noise_model = torch.cat((torch.flip(noise_right_tail[1:], dims=[0]), noise_right_tail))
signal_estimate = torch.clamp(mixture_histogram - noise_model, min=0)

report = {"config": {"data": data_spec, "n": document_count, "sample": unlabelled_sample,
                     "pair_budget": pair_budget, "seed": seed, "D": D},
          "unsupervised_threshold": unsupervised_threshold,
          "noise_anchor": D // 2,
          "mixture_mean": round(mixture_mean, 1),
          "curves": {"mixture": mixture_histogram.tolist(),
                     "noise_model": noise_model.tolist(),
                     "signal_estimate": signal_estimate.tolist()},
          "notions": {}}

for label, related_builder, unrelated_builder in notions:
    related_list = related_builder()
    unrelated_list = unrelated_builder()
    print(f"\n=== {label} ===")
    if len(related_list) < 100 or len(unrelated_list) < 100:
        print(f"  too few pairs to be meaningful (related {len(related_list)}, "
              f"unrelated {len(unrelated_list)}) -- skipped")
        report["notions"][label] = {"skipped": True, "related_pairs": len(related_list),
                                    "unrelated_pairs": len(unrelated_list)}
        continue

    related = pair_distances(related_list)
    unrelated = pair_distances(unrelated_list)
    threshold, miss, false = equal_error_threshold(related, unrelated)
    overlap = overlap_coefficient(related, unrelated)
    difference = unsupervised_threshold - threshold
    relative = abs(difference) / max(threshold, 1)

    print(f"  related   : {describe(related)}")
    print(f"  unrelated : {describe(unrelated)}")
    print(f"  distribution overlap            : {overlap:.1%}   "
          f"({'heavily overlapped' if overlap > 0.5 else 'well separated' if overlap < 0.2 else 'partially overlapped'})")
    print(f"  supervised equal-error threshold: {threshold}   "
          f"(miss {miss:.1%}, false alarm {false:.1%})")
    print(f"  unsupervised (SNS) threshold    : {unsupervised_threshold}")
    print(f"  difference                      : {difference:+d} bits = {relative:.2%} of the "
          f"supervised threshold")

    report["notions"][label] = {"related": describe(related), "unrelated": describe(unrelated),
                                "overlap": round(overlap, 4),
                                "supervised_eer_threshold": threshold,
                                "eer_miss_rate": round(miss, 4),
                                "eer_false_rate": round(false, 4),
                                "difference_bits": difference,
                                "difference_relative": round(relative, 4),
                                "related_histogram": histogram(related).to(torch.int64).tolist(),
                                "unrelated_histogram": histogram(unrelated).to(torch.int64).tolist()}

json.dump(report, open(output_path, "w"), indent=1)
print(f"\nsaved -> {output_path}")
print("\nReading: the DOMAIN notion is the one the warm-up threshold actually governs; QREL is the")
print("strict end of the range. A low overlap under either notion means Section 3.4.1's premise")
print("needs scoping for this corpus -- report it rather than restating the premise.\n")
