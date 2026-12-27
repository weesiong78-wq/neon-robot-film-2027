import OpenEXR, numpy as np
def write(path, rgb, half=True):
    a = np.ascontiguousarray(rgb.astype(np.float16 if half else np.float32))
    with OpenEXR.File({'compression': OpenEXR.ZIP_COMPRESSION, 'type': OpenEXR.scanlineimage}, {'RGB': a}) as f: f.write(path)
def read(path):
    """dict pass name -> float32 array, across all parts of a multi-part file"""
    out = {}
    with OpenEXR.File(path) as f:
        for p in f.parts:
            for k, c in p.channels.items(): out[k.replace('ViewLayer.', '').replace('Mist.Z', 'Mist')] = np.asarray(c.pixels, np.float32)
    return out
