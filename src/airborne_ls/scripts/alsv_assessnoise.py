#!/usr/bin/env python
"""
Assess noise, using voxel-reduced data
"""
import sys
import os
import argparse
import glob
import tempfile

import numpy as np
import laspy
from scipy.spatial import KDTree

from airborne_ls import lazfile_rw, voxels, const


def getCmdargs():
    """
    Get command line arguments
    """
    p = argparse.ArgumentParser(description="""
        Detect noise in the input LAZ files, and optionally reclassify it
        """)
    p.add_argument("--indir", help="Directory of LAZ files to process")
    p.add_argument("--flist", nargs='+', help="Individual LAZ file(s) to process")
    p.add_argument("--voxelsize", type=float, default=2.0,
        help="Size of voxels (metres) (default=%(default)s)")
    p.add_argument("--numneighbours", type=int, default=60,
        help="Number of neighbour points to compare with (default=%(default)s)")
    p.add_argument("--numstddev", type=float, default=10.0,
        help=("Given global mean and standard deviation of distance from neighbours, " +
              "an outlier has its mean distance to neighbours greater than this many " +
              "std-devs larger than global mean (default=%(default)s)"))
    p.add_argument("--mincloudgap", type=int, default=50,
        help="Minimum Z gap to indicate cloud (metres) (default=%(default)s)")
    p.add_argument("--writecsv", default=False, action="store_true",
        help=("Write CSV files of the detected noise and cloud points. The CSV files are " +
              "named as the input .las file, but with '.noise.csv' and '.cloud.csv' suffixes. " +
              "Default will just report noise & cloud counts to stdout"))
    p.add_argument("--reclassify", default=False, action="store_true",
        help=("Reclassify points as noise and re-write the affected files. Default will " +
              "not modify files"))
    p.add_argument("--noparallelread", default=False, action="store_true",
        help=("Disable laspy's parallel reading of LAS/LAZ files. By default, laspy will " +
              "try to use as many CPU cores as it can"))
    cmdargs = p.parse_args()

    return cmdargs


def main():
    """
    Main routine
    """
    cmdargs = getCmdargs()

    if cmdargs.indir is not None:
        filelist = sorted(glob.glob(f"{cmdargs.indir}/*.la[sz]"))
    elif cmdargs.flist is not None:
        filelist = cmdargs.flist

    laspyBackend = lazfile_rw.chooseLaspyBackend(noParallelRead=cmdargs.noparallelread)
    for filename in filelist:
        print(filename)
        data = laspy.read(filename, laz_backend=laspyBackend)
        # Don't reclassify things which are already noise
        isNoise = ((data.classification == const.PTCLASS_NOISE_LOWPOINT) |
                   (data.classification == const.PTCLASS_NOISE_HIGHPOINT))
        xyz = data.xyz
        (voxCoords, voxNdxLookup) = voxels.voxelReduce(xyz, cmdargs.voxelsize)
        voxOutlierMask = findStatisticalOutliers(voxCoords, cmdargs.numneighbours,
            cmdargs.numstddev)
        pointOutlierMask = voxels.voxelMaskToPointMask(voxOutlierMask, voxNdxLookup)
        pointOutlierMask = (pointOutlierMask & ~isNoise)
        if cmdargs.writecsv:
            # For the purposes of reporting get these as XYZ coords
            outlierCoords = xyz[pointOutlierMask]
            if len(outlierCoords) > 0:
                csvfile = filename.replace('.laz', '.noise.csv')
                np.savetxt(csvfile, outlierCoords, fmt='%.3f', delimiter=',')

        voxCloudMask = findClouds(voxCoords, cmdargs.mincloudgap)
        if voxCloudMask is not None:
            # Remove cloud voxels which are already identified as outliers
            voxCloudMask = (voxCloudMask & (~voxOutlierMask))
            pointCloudMask = voxels.voxelMaskToPointMask(voxCloudMask, voxNdxLookup)
            pointCloudMask = (pointCloudMask & ~isNoise)

            if cmdargs.writecsv:
                # For the purposes of reporting, get these as XYZ coords
                cloudCoords = xyz[pointCloudMask]
                if len(cloudCoords) > 0:
                    csvfile = filename.replace('.laz', '.cloud.csv')
                    np.savetxt(csvfile, cloudCoords, fmt='%.3f', delimiter=',')
        else:
            pointCloudMask = None

        if cmdargs.reclassify:
            reclassifyMask = pointOutlierMask
            if pointCloudMask is not None:
                reclassifyMask = reclassifyMask | pointCloudMask

            if np.count_nonzero(reclassifyMask) > 0:
                data.classification[reclassifyMask] = const.PTCLASS_NOISE_HIGHPOINT
                dirname = os.path.dirname(filename)
                (fd, tmpfilename) = tempfile.mkstemp(prefix='alsv_tmp_', suffix='.laz', dir=dirname)
                os.close(fd)
                data.write(tmpfilename, laz_backend=laspyBackend)
                os.replace(tmpfilename, filename)

        simpleReport(pointOutlierMask, pointCloudMask)


def findStatisticalOutliers(xyz, numNeighbours, numStdDev):
    """
    Mimics Open3D remove_statistical_outlier()

    Parameters
    ----------
    xyz : (N,3) ndarray
    numNeighbours : int
    numStdDev : float

    Returns
    -------
    outlierMask : ndarray
    """
    tree = KDTree(xyz)

    # First neighbour is the point itself
    distances, _ = tree.query(xyz, k=numNeighbours + 1)
    distances = distances[:, 1:]

    mean_distances = np.mean(distances, axis=1)
    global_mean = np.mean(mean_distances)
    global_std = np.std(mean_distances)

    threshold = global_mean + numStdDev * global_std

    outlierMask = (mean_distances > threshold)

    return outlierMask


def findClouds(xyz, gap_threshold):
    """
    Detect possible cloud points by finding large gaps in the
    elevation distribution. Returns a boolean mask of cloud points
    or None if no cloud layer is detected.
    """
    z_sorted = np.sort(xyz[:, 2])
    gaps = np.diff(z_sorted)

    # If we don't find any cloud
    cloudMask = None

    largeGapsMask = (gaps > gap_threshold)
    large_gaps = gaps[largeGapsMask]
    if large_gaps.size > 0:
        median_Z = np.median(z_sorted)

        # The indexes of the large gaps
        idx = np.where(largeGapsMask)[0]
        if idx.size > 0:
            # The Z value of the point at the top of the first large gap
            z_threshold = z_sorted[idx[0] + 1]

            if z_threshold > median_Z:
                # We are reasonably confident we actually have cloud, so make a mask of
                # those points
                cloudMask = (xyz[:, 2] > z_threshold)

    return cloudMask


def simpleReport(pointOutlierMask, pointCloudMask):
    """
    Print a simple report to stdout
    """
    numNoise = np.count_nonzero(pointOutlierMask)
    numCloud = np.count_nonzero(pointCloudMask)
    if numNoise > 0:
        print(f"Found {numNoise} noise points")
    if numCloud > 0:
        print(f"Found {numCloud} cloud points")


if __name__ == "__main__":
    main()
