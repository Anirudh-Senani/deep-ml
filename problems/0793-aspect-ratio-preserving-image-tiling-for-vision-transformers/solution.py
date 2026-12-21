import numpy as np

def tile_image(image, tile_size, max_tiles):
    image = np.asarray(image)
    H, W, C = image.shape
    target_ar = H / W
    best_key = None
    best = (1, 1)
    for nh in range(1, max_tiles + 1):
        for nw in range(1, max_tiles + 1):
            if nh * nw > max_tiles:
                continue
            ar = nh / nw
            diff = abs(ar - target_ar)
            key = (diff, nh * nw, nh)
            if best_key is None or key < best_key:
                best_key = key
                best = (nh, nw)
    nh, nw = best
    new_H = nh * tile_size
    new_W = nw * tile_size
    row_idx = np.minimum((np.arange(new_H) * H / new_H).astype(int), H - 1)
    col_idx = np.minimum((np.arange(new_W) * W / new_W).astype(int), W - 1)
    resized = image[row_idx[:, None], col_idx[None, :]]
    tiles = []
    for i in range(nh):
        for j in range(nw):
            tiles.append(resized[i*tile_size:(i+1)*tile_size, j*tile_size:(j+1)*tile_size])
    return np.stack(tiles, axis=0).tolist()
