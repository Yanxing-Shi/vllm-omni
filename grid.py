import av, numpy as np, sys
from PIL import Image
names = sys.argv[2:]
rows = []
for n in names:
    fr = [f.to_ndarray(format="rgb24") for f in av.open(n + ".mp4").decode(video=0)]
    rows.append(np.concatenate([fr[i][::2, ::2] for i in (0, 40, 80)], axis=1))
Image.fromarray(np.concatenate(rows, axis=0)).save(sys.argv[1])
