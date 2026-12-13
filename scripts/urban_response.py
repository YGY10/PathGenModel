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

    def __init__(self, old_count, pairs, old_per_batch, new_per_batch, steps, seed):
        if new_per_batch % 2:
            raise ValueError('new_per_batch must be even for complete road pairs')
        self.pairs = pairs
        super().__init__(old_count, len(pairs), old_per_batch, new_per_batch // 2, steps, seed)

    def __iter__(self):
        for batch in super().__iter__():
            old = [i for i in batch if i < self.old_count]
            new = [self.old_count + j for i in batch if i >= self.old_count
                   for j in self.pairs[i - self.old_count]]
            yield old + new


def response_loss(pred, gt, valid, new_per_batch):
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

    errors = F.smooth_l1_loss(delta(pred), delta(gt), beta=1., reduction='none').mean(-1)
    return (errors.sum(1) / common.sum(1).clamp_min(1)).mean()
