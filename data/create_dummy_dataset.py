"""
create_dummy_dataset.py
-----------------------
Generates synthetic placeholder images for demo purposes.
Run this BEFORE training if you don't have the real FaceForensics++ dataset yet.

Real images: ellipse face shape + skin tone fill + gaussian noise
Fake images: same as real + checkerboard artifact in corner (simulates GAN grid artifacts)
"""

import os
import numpy as np
import cv2

OUTPUT_REAL = "data/processed/real"
OUTPUT_FAKE = "data/processed/fake"
N_IMAGES = 20  # 20 real + 20 fake


def make_face_image(size=224):
    """
    Generate a synthetic face-like image.
    - Dark background
    - Skin-tone ellipse in center (the "face")
    - Gaussian noise to simulate texture
    """
    img = np.zeros((size, size, 3), dtype=np.uint8)

    # Background: dark gray
    img[:] = (30, 30, 30)

    # Draw skin-tone ellipse as the "face"
    center = (size // 2, size // 2)
    axes = (size // 3, size // 2 - 10)
    skin_color = (180, 140, 100)  # BGR skin tone
    cv2.ellipse(img, center, axes, 0, 0, 360, skin_color, -1)

    # Add two dark circles for eyes
    eye_y = size // 2 - 20
    left_eye = (size // 2 - 35, eye_y)
    right_eye = (size // 2 + 35, eye_y)
    cv2.circle(img, left_eye, 12, (40, 30, 20), -1)
    cv2.circle(img, right_eye, 12, (40, 30, 20), -1)

    # Add a simple mouth curve
    mouth_start = (size // 2 - 30, size // 2 + 35)
    mouth_end = (size // 2 + 30, size // 2 + 35)
    cv2.line(img, mouth_start, mouth_end, (100, 60, 40), 3)

    # Add random Gaussian noise for texture realism
    noise = np.random.normal(0, 8, img.shape).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    return img


def add_gan_artifact(img, block_size=8):
    """
    Add a checkerboard pattern in the bottom-right corner.
    This simulates the grid-like GAN artifacts that deepfake detectors look for —
    caused by upsampling layers in generator networks (checkerboard artifact).
    """
    img = img.copy()
    h, w = img.shape[:2]
    region_size = 40  # 40x40 pixel artifact region

    for row in range(0, region_size, block_size):
        for col in range(0, region_size, block_size):
            y = h - region_size + row
            x = w - region_size + col
            # Alternate between white and dark blocks
            if (row // block_size + col // block_size) % 2 == 0:
                img[y:y+block_size, x:x+block_size] = (220, 220, 220)
            else:
                img[y:y+block_size, x:x+block_size] = (20, 20, 20)

    return img


def main():
    os.makedirs(OUTPUT_REAL, exist_ok=True)
    os.makedirs(OUTPUT_FAKE, exist_ok=True)

    print(f"Generating {N_IMAGES} real images...")
    for i in range(N_IMAGES):
        img = make_face_image()
        path = os.path.join(OUTPUT_REAL, f"real_{i:04d}.jpg")
        cv2.imwrite(path, img)

    print(f"Generating {N_IMAGES} fake images (with GAN checkerboard artifact)...")
    for i in range(N_IMAGES):
        img = make_face_image()
        img = add_gan_artifact(img)
        path = os.path.join(OUTPUT_FAKE, f"fake_{i:04d}.jpg")
        cv2.imwrite(path, img)

    total = N_IMAGES * 2
    print(f"\n✓ Dummy dataset ready — {total} images total")
    print(f"  Real: {OUTPUT_REAL}/")
    print(f"  Fake: {OUTPUT_FAKE}/")
    print("\nNext steps:")
    print("  • Run training:  python training/train.py")
    print("  • Or follow data/download_instructions.md for FaceForensics++")


if __name__ == "__main__":
    main()
