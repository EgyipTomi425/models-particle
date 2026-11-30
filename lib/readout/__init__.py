"""Longitudinal readout channels for the LFHCal (particle issue #3).

The 60 tile layers of a tower are summed into C contiguous readout channels. This package measures, without a network,
how much energy of two overlapping showers (A and B) a partition mixes inside one readout cell, finds the optimal
partitions exactly, and evaluates any number of partitions on the GPU.

    partitions.py  partitions, exact dynamic programming, enumeration of constrained partitions
    oracle.py      per-event interval costs W(i, j) from a combined A+B hit file
    exhaustive.py  all partitions on the GPU, through the C++/CUDA program in cuda/
    towers.py      cells on the absolute tower lattice
    train.py       GPU-resident batches for any partition, loss, metrics, training
    net.py, net2.py  segmentation networks (depth tokens + 2D U-Net; factorised (2+1)D)
"""
