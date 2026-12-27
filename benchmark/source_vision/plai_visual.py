"""Video-only PLAI contract shared by the pixel, pose and training stages."""
from math import ceil

MASK = (0, 0, .35, .28)
# Physical display mounted high on the right wall of the PLAI court.
WALL = (.65, 0, .35, .15)


def hide(image, value=0):
    """Erase the scoreboard on each native-resolution plane before resampling."""
    h, w = image.shape[:2]
    image[:ceil(h * MASK[3]), :ceil(w * MASK[2])] = value
    image[:ceil(h * WALL[3]), int(w * WALL[0]):] = value


def metadata():
    return dict(audioUsed=False, overlayMasked=True, mask=list(MASK))


def require_visual(result):
    if (not isinstance(result, dict) or result.get('audioUsed') is not False
            or result.get('overlayMasked') is not True or result.get('mask') != list(MASK)
            or 'audio' in result or 'audioPrefixes' in result):
        raise ValueError('expected masked, video-only PLAI extraction')


def require_court_mask(result):
    """Legacy PARI data retain their own camera preset."""
    if result.get('mask') != [0, 0, .301, .235]:
        require_visual(result)
