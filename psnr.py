import av, numpy as np, sys
def frames(p):
    c = av.open(p); return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)]).astype(np.float32)
ref = frames("sdpa_r1.mp4")
for name in sys.argv[1:]:
    x = frames(name + ".mp4")
    mse = ((x - ref) ** 2).mean(axis=(1, 2, 3))
    psnr = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-9))
    print(f"{name}: frames={len(x)} PSNR vs sdpa_r1 mean={psnr.mean():.2f} dB min={psnr.min():.2f} dB")
