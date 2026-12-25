"""Fixed-Guide training pairs and trajectory-difference supervision."""
from collections import defaultdict

import torch
from torch.nn import functional as F

from Dataset.replay import MixedReplayBatchSampler


def road_pairs(rows):
    """Return row indices ordered by road displacement, never by file order."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row['metadata']['road_pair_group']].append(i)
    pairs = []
    for key, indices in sorted(groups.items()):
        if len(indices) != 2:
            raise ValueError(f'{key}: need exactly two training roads')
        lo, hi = sorted(indices, key=lambda i: rows[i]['metadata']['road_amplitude_m'])
        a, b = rows[lo], rows[hi]
        ma, mb = a['metadata'], b['metadata']
        if not ma['road_amplitude_m'] < 0 < mb['road_amplitude_m']:
            raise ValueError(f'{key}: need opposite road shifts')
        if (any(a[k] != b[k] for k in ('prototype_family', 'navigation', 'reference_line'))
                or any(ma[k] != mb[k] for k in ('kind', 'pose_name', 'quality', 'guide_variant'))):
            raise ValueError(f'{key}: pair must share family, pose, quality, Guide and navigation')
        if a['gt_path'] == b['gt_path'] or not any(
                x and y for x, y in zip(a['gt_valid_mask'][1:], b['gt_valid_mask'][1:])):
            raise ValueError(f'{key}: need distinct targets with shared valid stations')
        pairs.append((lo, hi))
    return pairs


class PairedReplayBatchSampler(MixedReplayBatchSampler):
    """Sample pair IDs, then emit old rows followed by adjacent (-,+) new rows."""

    def __init__(self, old_count, pairs, old_per_batch, new_per_batch, steps, seed, pair_kinds=None):
        if new_per_batch % 2:
            raise ValueError('new_per_batch must be even for complete road pairs')
        self.pairs = pairs
        super().__init__(old_count, len(pairs), old_per_batch, new_per_batch // 2, steps, seed)
        self.groups = {}
        if pair_kinds is not None:
            if len(pair_kinds) != len(pairs):
                raise ValueError('Need one kind for each pair')
            for index, kind in enumerate(pair_kinds):
                self.groups.setdefault(kind, []).append(index)
            if self.new_per_batch % len(self.groups):
                raise ValueError('Need equal complete pairs per kind')
            self.groups = dict(sorted(self.groups.items()))
            self.per_kind = self.new_per_batch // len(self.groups)
            if any(len(group) < self.per_kind for group in self.groups.values()):
                raise ValueError('Insufficient pairs in a kind')

    def __iter__(self):
        # Preserve the original old replay stream. With balanced sampling only
        # the new pair IDs change; each batch still has the same total size.
        def stream(group, salt):
            rng = torch.Generator().manual_seed(self.seed+1000003*self.epoch+salt)
            while True:
                yield from (group[j] for j in torch.randperm(len(group),generator=rng).tolist())

        streams = [stream(group, 100+i) for i,group in enumerate(self.groups.values())]
        mix = torch.Generator().manual_seed(self.seed+1000003*self.epoch+200)
        for batch in super().__iter__():
            old = [i for i in batch if i < self.old_count]
            pair_ids = [i-self.old_count for i in batch if i >= self.old_count]
            if streams:
                pair_ids = []
                for it in streams:
                    chosen = []
                    while len(chosen) < self.per_kind:
                        index = next(it)
                        if index not in chosen:chosen.append(index)
                    pair_ids.extend(chosen)
                order = torch.randperm(len(pair_ids),generator=mix).tolist()
                pair_ids = [pair_ids[i] for i in order]
            new = [self.old_count+j for i in pair_ids for j in self.pairs[i]]
            yield old + new


def response_loss(pred, gt, valid, new_per_batch, region_balance=False):
    """Smooth L1 on XY differences at matched 1 m arc-length stations.

    Both roads share the ego frame. Only the new pairs at the end of the batch
    contribute, and only where both labels are valid. Station zero is fixed.
    """
    if new_per_batch < 2 or new_per_batch % 2 or new_per_batch > len(pred):
        raise ValueError('Incomplete pairs in batch')
    mask = valid[-new_per_batch:, 1:].bool()
    common = mask[0::2] & mask[1::2]

    def delta(x):
        x = x[-new_per_batch:, 1:]
        x = torch.where(common.repeat_interleave(2, dim=0).unsqueeze(-1), x, 0.)
        return x[1::2] - x[0::2]

    target_delta = delta(gt)
    errors = F.smooth_l1_loss(delta(pred), target_delta, beta=1., reduction='none').mean(-1)
    if not region_balance:
        return (errors.sum(1) / common.sum(1).clamp_min(1)).mean()

    # Each pair contributes a comparable correction signal even if the road
    # change affects only a short downstream section. The unchanged region
    # still penalizes unnecessary movement. The labels are used only in loss.
    changed = common & (target_delta.norm(dim=-1) > .25)
    quiet = common & ~changed
    changed_count, quiet_count = changed.sum(1), quiet.sum(1)
    changed_mean = (errors*changed).sum(1) / changed_count.clamp_min(1)
    quiet_mean = (errors*quiet).sum(1) / quiet_count.clamp_min(1)
    wc = .75*(changed_count > 0).to(errors.dtype)
    wq = .25*(quiet_count > 0).to(errors.dtype)
    return ((wc*changed_mean + wq*quiet_mean) / (wc+wq).clamp_min(1e-6)).mean()
