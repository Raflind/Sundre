import argparse
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

def base_matrices():
    B0 = np.array([
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [0, 1, 1, 0],
    ], dtype=np.uint8)

    B1 = np.array([
        [0, 0, 1, 1],
        [0, 1, 0, 1],
        [1, 0, 0, 1],
    ], dtype=np.uint8)

    return B0, B1

def image_encrypt(input_path, output_dir, seed=None):
        img = Image.open(input_path).convert("RGB")
        arr = np.array(img, dtype=np.uint8)
     
        rng = np.random.default_rng(seed)
        s1 = rng.integers(0, 256, size=arr.shape, dtype=np.uint8)
        s2 = rng.integers(0, 256, size=arr.shape, dtype=np.uint8)
        s3 = arr ^ s1 ^ s2
     
        os.makedirs(output_dir, exist_ok=True)
        paths = []
        for i, share in enumerate([s1, s2, s3], 1):
            path = os.path.join(output_dir, f"share{i}.png")
            Image.fromarray(share, "RGB").save(path)
            paths.append(path)
     
        return paths

def image_decrypt(share_paths, output_path):
    arrays = [np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
              for p in share_paths]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Share images must all be the same size; got {shapes}")
 
    result = arrays[0].copy()
    for a in arrays[1:]:
        result = result ^ a
 
    Image.fromarray(result, "RGB").save(output_path)
    return output_path

def _encrypt_binary_channel(binary_channel, rng):
    B0, B1 = base_matrices()
    H, W = binary_channel.shape
    cond = binary_channel[:, :, None, None] == 1
    base = np.where(cond, B1[None, None, :, :], B0[None, None, :, :])
    rand_keys = rng.random((H, W, 4))
    perm = np.argsort(rand_keys, axis=-1)
    perm_b = np.broadcast_to(perm[:, :, None, :], (H, W, 3, 4))
    permuted = np.take_along_axis(base, perm_b, axis=-1)

    shares = []
    for s in range(3):
        block = permuted[:, :, s, :]
        out = np.zeros((2 * H, 2 * W), dtype=np.uint8)
        out[0::2, 0::2] = block[:, :, 0]
        out[0::2, 1::2] = block[:, :, 1]
        out[1::2, 0::2] = block[:, :, 2]
        out[1::2, 1::2] = block[:, :, 3]
        shares.append(out)
    return shares

def _channel_to_binary(channel_array_uint8):
    img = Image.fromarray(channel_array_uint8, mode="L")
    bw = np.array(img.convert("1"))
    return (~bw).astype(np.uint8)

def _binary_to_channel(binary_array):
    return np.where(binary_array == 1, 0, 255).astype(np.uint8)

def main():
    parser = argparse.ArgumentParser(
        description="(3,3) Secret Image Sharing — XOR (perfect) or classic VC",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="command", required=True)
 
    enc = sub.add_parser("encrypt", help="Split a secret image into 3 shares")
    enc.add_argument("input_image")
    enc.add_argument("output_dir", help="Directory for share1.png, share2.png, share3.png")
    enc.add_argument("--seed", type=int, default=None)
 
    dec = sub.add_parser("decrypt", help="Reconstruct the secret from 3 shares")
    dec.add_argument("share1")
    dec.add_argument("share2")
    dec.add_argument("share3")
    dec.add_argument("output_image")
    
    args = parser.parse_args()
 
    if args.command == "encrypt":
        fn = image_encrypt
        paths = fn(args.input_image, args.output_dir, seed=args.seed)
        print("Shares :")
        for p in paths:
            print(f"  {p}")
 
    elif args.command == "decrypt":
        share_dir = os.path.dirname(os.path.abspath(args.share1))
        out = image_decrypt([args.share1, args.share2, args.share3], args.output_image)
        print(f"Reconstructed (XOR, pixel-perfect): {out}")
 
if __name__ == "__main__":
    main()