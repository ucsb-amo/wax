import numpy as np
from waxa.config.img_types import img_types as img

def process_ODs(raw_ODs,roi):
    '''
    From an ndarray of ODs (dimensions n1 x n2 x ... x nN x px x py, where ni is
    the length of the ith xvar, and px and py are the dimensions in pixels of
    the images), crops to a preset ROI based on in what stage of cooling the
    images were taken. Then computes transverse-integrated "sum_od" for each
    axis.

    Parameters
    ----------
    raw_ODs: ndarray 
        An n1 x n2 x ... x nN x px x py ndarray of uncropped ODs.

    roi: kexp.analysis.ROI
        The ROI object to use for the crop.
    
    Returns
    -------
    ODs: ArrayLike
        The cropped ODs
    summedODx: ArrayLike summedODy: ArrayLike
    summedODy: ArrayLike
    '''
    ODs = roi.crop(raw_ODs)
    ODs: np.ndarray
    sum_od_y = np.sum(ODs,ODs.ndim-1)
    sum_od_x = np.sum(ODs,ODs.ndim-2)

    return ODs, sum_od_x, sum_od_y

def sum_blocks(images, block):
    """The counts of ``images`` (..., py, px) summed over block x block pixels.
    The blocks start at pixel (0, 0); one cut off by the edge sums what it has."""
    images = np.asarray(images)
    dtype = np.int64 if np.issubdtype(images.dtype, np.integer) else float
    for axis in (-2, -1):
        starts = np.arange(0, images.shape[axis], block)
        images = np.add.reduceat(images, starts, axis=axis, dtype=dtype)
    return images

def spread_blocks(blocks, block, shape):
    """The inverse layout of sum_blocks: every pixel of an image of ``shape``
    (py, px) gets the value of its block."""
    py, px = shape
    return blocks[..., np.arange(py) // block, :][..., np.arange(px) // block]

def compute_OD(atoms,light,dark,imaging_type=img.ABSORPTION,block=1,clip=True):
    '''
    From a list of images (length 3*n, where n is the number of runs), computes
    OD. Crops to a preset ROI based on in what stage of cooling the images were
    taken.

    Parameters
    ----------
    img_atoms: list 
        An n x px x py list of images of n images, px x py pixels. Images with atoms+light.

    img_light: list 
        An n x px x py list of images of n images, px x py pixels. Images with only light.

    img_dark: list 
        An n x px x py list of images of n images, px x py pixels. Images with no light, no atoms.

    block: int
        Sum the counts over block x block pixels before the OD is computed.
        The log of a noisy count is biased, and less so for the summed counts.
        The result keeps the shape of the images (each pixel holds the OD of
        its block), so pixel coordinates, the pixel size and sums over pixels
        mean the same as without it.

    clip: bool
        Set OD < 0 to 0 (absorption images). That turns the noise of an empty
        background into a positive OD.

    Returns
    -------
    ODsraw: ArrayLike
        The uncropped ODs
    '''
    
    if block > 1 and np.asarray(atoms).size:
        shape = np.shape(atoms)[-2:]
        od = compute_OD(*(sum_blocks(im, block) for im in (atoms, light, dark)),
                        imaging_type=imaging_type, clip=clip)
        return spread_blocks(od, block, shape)

    dtype = atoms.dtype
    if dtype == np.dtype('uint8'):
        new_dtype = np.int16
    elif dtype == np.dtype('uint16'):
        new_dtype = np.int32
    else:
        new_dtype = np.int32

    atoms_only = atoms.astype(new_dtype) - dark.astype(new_dtype)
    light_only = light.astype(new_dtype) - dark.astype(new_dtype)

    atoms_only[atoms_only < 0] = 0
    light_only[light_only < 0] = 0

    It_over_I0 = np.divide(atoms_only, light_only, 
                out=np.zeros(atoms_only.shape, dtype=float), 
                where=light_only!=0)

    if imaging_type == img.ABSORPTION:
        OD = -np.log(It_over_I0,
                        out=np.zeros(atoms_only.shape, dtype=float), 
                        where= It_over_I0!=0)
        if clip:
            OD[OD<0] = 0
    else:
        OD = It_over_I0

    return OD
