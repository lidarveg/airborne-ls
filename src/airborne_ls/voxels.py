"""
Some extra routines for voxel operations on 3D point cloud.
"""
import numpy as np
from numba import njit
from numba import types
from numba.typed import Dict


def voxelIndices(xyz, voxelSize):
    """
    Turn point (x, y, z) coords into voxel indices for each point
    """
    (x, y, z) = (xyz[:, 0], xyz[:, 1], xyz[:, 2])
    gridXmin = np.floor(x.min() / voxelSize) * voxelSize
    gridYmin = np.floor(y.min() / voxelSize) * voxelSize
    gridZmin = np.floor(z.min() / voxelSize) * voxelSize

    ndx_0 = np.floor((x - gridXmin) / voxelSize).astype(np.uint32)
    ndx_1 = np.floor((y - gridYmin) / voxelSize).astype(np.uint32)
    ndx_2 = np.floor((z - gridZmin) / voxelSize).astype(np.uint32)

    voxNdx = np.column_stack((ndx_0, ndx_1, ndx_2))
    gridMins = np.array((gridXmin, gridYmin, gridZmin))

    return (gridMins, voxNdx)


def voxelReduce(xyz, voxelSize):
    """
    Reduce the given point coordinates to coordinates of the voxels which
    have at least one point. Voxel coords are (x, y, z) coords of the
    voxel centres.
    """
    (gridMins, voxNdx) = voxelIndices(xyz, voxelSize)

    # Unique voxel indices
    voxNdxUnique = np.unique(voxNdx, axis=0)

    # Coordinates of voxel centres
    voxCoords = voxNdxUnique * voxelSize + 0.5 * voxelSize
    for i in range(3):
        voxCoords[:, i] += gridMins[i]

    # Make a lookup table we can use to go from point index to voxel index
    voxNdxLookup = makeVoxLookup(voxNdx, voxNdxUnique)

    return (voxCoords, voxNdxLookup)


voxNdxDictKeyType = types.UniTuple(types.uint32, 3)


@njit
def makeVoxLookup(voxNdx, voxNdxUnique):
    """
    Make a lookup table to translate from point row index to voxel row index
    """
    voxNdxDict = Dict.empty(key_type=voxNdxDictKeyType,
                      value_type=types.uint32)

    numVox = len(voxNdxUnique)
    for i in range(numVox):
        voxNdxArr = voxNdxUnique[i]
        voxNdxDict[(voxNdxArr[0], voxNdxArr[1], voxNdxArr[2])] = np.uint32(i)

    numPts = len(voxNdx)
    lookup = np.zeros(numPts, dtype=np.uint32)
    for i in range(numPts):
        voxNdxArr = voxNdx[i]
        lookup[i] = voxNdxDict[(voxNdxArr[0], voxNdxArr[1], voxNdxArr[2])]

    return lookup


@njit
def voxelMaskToPointMask(voxelMask, voxNdxLookup):
    """
    Convert the given voxel-level boolean mask to a point-level one
    """
    numPts = len(voxNdxLookup)
    pointMask = np.zeros((numPts,), dtype=np.bool)
    for i in range(numPts):
        voxRow = voxNdxLookup[i]
        if voxelMask[voxRow]:
            pointMask[i] = True
    return pointMask
