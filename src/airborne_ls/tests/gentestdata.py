"""
Generate a test file of Lidar point data. This can then be used to run unit tests
of the various components of the package.

"""
import numpy as np
import laspy
import pyproj

from airborne_ls import const


def generateTestPointData(filename):
    """
    Generate a single file of Lidar point data.

    Parameters:
      filename (str): Name of file in which to write generated data
    """
    epsg = 28356    # UTM56, AMG

    # A regular grid of (x, y) points. The values below give us 4 points / square metre
    n = 2000
    step = 0.5
    (xMin, yMin) = (485000 + step / 2, 6963000 + step / 2)
    (xMax, yMax) = (xMin + n * step, yMin + n * step)
    # The (x, y) coordinates of every point
    (y, x) = np.mgrid[yMin:yMax:step, xMin:xMax:step]
    y = np.flip(y, axis=0)

    # Assign some Z values to each point.
    # Begin with flat ground at 100m, with a bilinear smooth fall of 2m, from the
    # bottom-left to the top-right. We want a small fall so our flow accumulation
    # will not be completely flummoxed.
    drop = 2
    hgtBL = 100
    hgtTL = hgtBL - drop / 2
    hgtBR = hgtBL - drop / 2
    hgtTR = hgtBL - drop
    # Bilinear interpolation between these 4 corners
    z = (
        hgtBL * ((xMax - x) / (xMax - xMin)) * ((yMax - y) / (yMax - yMin)) +
        hgtBR * ((x - xMin) / (xMax - xMin)) * ((yMax - y) / (yMax - yMin)) +
        hgtTL * ((xMax - x) / (xMax - xMin)) * ((y - yMin) / (yMax - yMin)) +
        hgtTR * ((x - xMin) / (xMax - xMin)) * ((y - yMin) / (yMax - yMin))
    )

    # Add a conical hill
    (hillCtrX, hillCtrY) = (485280, 6963750)
    hillRadius = 75
    hMax = 50
    d = np.sqrt((x - hillCtrX)**2 + (y - hillCtrY)**2)
    hgt = hMax * (1 - d / hillRadius)
    hgtGt0 = (hgt > 0)
    z[hgtGt0] = z[hgtGt0] + hgt[hgtGt0]

    classification = np.full(x.shape, const.PTCLASS_GROUND, dtype=np.uint8)

    # Add a gully. It starts at the bottom of the hill (with Z == 100m) and runs east, down
    # to z == (100 - endDepth)
    (gullyStartX, gullyStartY) = (hillCtrX + hillRadius, hillCtrY)
    (gullyEndX, gullyEndY) = (xMax, gullyStartY)
    gullyLen = gullyEndX - gullyStartX
    endDepth = 30
    # Slope of gully sides (running in Y direction)
    slopeY = np.radians(15)
    tanSlopeY = np.tan(slopeY)
    slopeRun = endDepth / tanSlopeY
    # A mask for the rectangle surrounding the gully
    gullySthEdge = gullyEndY - slopeRun
    gullyNthEdge = gullyEndY + slopeRun
    gullyRectangleMask = ((x > gullyStartX) & (x <= gullyEndX) &
                         (y > gullySthEdge) & (y <= gullyNthEdge))
    # Masks for the north and south slopes of the gully
    gullySthMask = (gullyRectangleMask & (y < gullyEndY))
    gullyNthMask = (gullyRectangleMask & (y >= gullyEndY))

    # Compute depth for each slope
    gullyDepthSth = ((endDepth * (y - gullySthEdge) / slopeRun) *
                     (x - gullyStartX) / gullyLen).clip(0, endDepth)
    gullyDepthNth = ((endDepth * (gullyNthEdge - y) / slopeRun) *
                     (x - gullyStartX) / gullyLen).clip(0, endDepth)
    # Subtract from Z
    z[gullySthMask] = z[gullySthMask] - gullyDepthSth[gullySthMask]
    z[gullyNthMask] = z[gullyNthMask] - gullyDepthNth[gullyNthMask]

    # Add a circular lake in the south-west quadrant. This will have sloping sides and a
    # flat bottom, and all bottom points (i.e. lake surface) will be classified as water
    # returns instead of ground.
    (lakeCtrX, lakeCtrY) = (485280, 6963250)
    lakeRadius = 100
    depthMax = 50
    d = np.sqrt((x - lakeCtrX)**2 + (y - lakeCtrY)**2)
    depth = depthMax * (1 - d / lakeRadius)
    depthGt0 = (depth > 0)
    middleOfLake = (d < 0.75 * lakeRadius)
    depthToWater = depth[middleOfLake].min()
    depth[middleOfLake] = depthToWater
    z[depthGt0] = z[depthGt0] - depth[depthGt0]
    # Convert points in the middle to water returns
    classification[middleOfLake] = const.PTCLASS_WATER

    # Create some trees in the south-east quadrant
    forestXmin = (xMin + xMax) / 2
    forestYmin = yMin + (yMax - yMin) * 0.3
    (numTreesX, numTreesY) = (7, 5)
    (treeRadius, treeHeight) = (10.0, 25.0)
    treeList = []
    for i in range(numTreesY):
        for j in range(numTreesX):
            treeCtrX = forestXmin + j * treeRadius
            treeCtrY = forestYmin + i * treeRadius
            newTree = genTree(treeHeight, treeRadius, treeCtrX, treeCtrY)
            treeList.append(newTree)
    treeX = np.concatenate([t[0] for t in treeList])
    treeY = np.concatenate([t[1] for t in treeList])
    treeZ = hgtBR + np.concatenate([t[2] for t in treeList])
    treeCl = np.concatenate([t[3] for t in treeList])

    # Create the output file and write the points
    header = laspy.LasHeader(point_format=1, version="1.4")
    header.offsets = np.array([0.0, 0.0, 0.0])
    header.scales = np.array([0.01, 0.01, 0.01])
    # Include projection
    crsObj = pyproj.CRS.from_epsg(epsg)
    header.add_crs(crsObj)

    pts = laspy.LasData(header)
    pts.x = np.concatenate([x.flatten(), treeX])
    pts.y = np.concatenate([y.flatten(), treeY])
    pts.z = np.concatenate([z.flatten(), treeZ])
    pts.classification = np.concatenate([classification.flatten(), treeCl])

    # An initial kludge for return counts. Hope to do better with this later on
    pts.num_returns[:] = 1
    pts.return_num[:] = 1

    pts.write(filename)


def genTree(height, radius, ctrX, ctrY):
    """
    Generate some canopy points for a tree with the given height and radius. The
    (x, y) coordinates are centred on the given (ctrX, ctrY) location.

    Parameters:
      height (float): Height (metres) of top of tree canopy
      radius (float): Radius (metres) of circular canopy
      ctrX, ctrY (float): (X, Y) coordinates of centre of tree

    Returns:
      x, y, z (float arrays): Arrays of x, y & z point coordinates
      classification (uint8 array): Lidar classification of each point
    """
    # Fill a cubical volume with points on a regular grid
    s = 1.45     # Grid spacing. Chosen to avoid lining up with pixels or ground points
    sv = s * 3  # Vertical spacing
    (x, y, z) = np.mgrid[-radius:radius:s, -radius:radius:s, -radius:radius:sv]
    # Now select just the points within the sphere
    r = np.sqrt(x**2 + y**2 + z**2)
    inSphere = (r < radius)
    (x, y, z) = (x[inSphere], y[inSphere], z[inSphere])

    # Shift to (ctrX, ctrY)
    x += ctrX
    y += ctrY

    # Lift points so the top reaches height
    z += height - radius
    # Now select only points which are above ground
    if height < (2 * radius):
        aboveGround = (z > 0)
        (x, y, z) = (x[aboveGround], y[aboveGround], z[aboveGround])

    classification = np.full(x.shape, const.PTCLASS_LOWVEGETATION, dtype=np.uint8)
    classification[z > 2] = const.PTCLASS_MEDIUMVEGETATION
    classification[z > 8] = const.PTCLASS_HIGHVEGETATION

    return (x, y, z, classification)
