import os
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import map_coordinates, gaussian_filter
import matplotlib.pyplot as plt
from pathlib import Path
import random
from tqdm import tqdm

# -------------------------------
# 1. Core Transformation Functions
# -------------------------------

def elastic_deform(image, alpha=20, sigma=3, random_state=None):
    """
    Elastic deformation for stroke warping.
    Args:
        image: numpy array (H, W) or (H, W, 1)
        alpha: deformation intensity
        sigma: smoothness of deformation
    """
    if random_state is None:
        random_state = np.random.RandomState(None)
    
    shape = image.shape[:2]
    
    # Generate random displacement fields
    dx = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    dy = gaussian_filter((random_state.rand(*shape) * 2 - 1), sigma) * alpha
    
    # Create meshgrid and apply displacements
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = np.reshape(y + dy, (-1, 1)), np.reshape(x + dx, (-1, 1))
    
    # Map coordinates
    distorted = map_coordinates(image, indices, order=1, mode='constant', cval=0)
    return distorted.reshape(shape)

def stroke_thickness_variation(image, thickness_factor):
    """
    Vary stroke thickness using morphological dilation/erosion.
    """
    kernel_size = max(1, int(abs(thickness_factor) * 3))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    
    if thickness_factor > 0:
        # Thicken strokes
        return cv2.dilate(image, kernel, iterations=int(thickness_factor * 5))
    else:
        # Thin strokes
        return cv2.erode(image, kernel, iterations=int(abs(thickness_factor) * 5))

def add_stroke_noise(image, noise_level=0.02):
    """
    Add realistic stroke artifacts (small gaps, extra dots).
    """
    noisy = image.copy()
    h, w = image.shape
    
    # Random salt-and-pepper noise (simulates ink spots)
    salt_mask = np.random.random((h, w)) < noise_level / 2
    pepper_mask = np.random.random((h, w)) < noise_level / 2
    noisy[salt_mask] = 255
    noisy[pepper_mask] = 0
    
    # Random thin line breaks
    num_breaks = np.random.randint(0, max(1, int(noise_level * 100)))
    for _ in range(num_breaks):
        x = np.random.randint(0, w - 5)
        y = np.random.randint(0, h - 5)
        noisy[y:y+2, x:x+5] = 0  # Create small gap
    
    return noisy

def rotate_and_scale(image, angle_range=(-15, 15), scale_range=(0.85, 1.15)):
    """
    Apply rotation and scaling.
    """
    h, w = image.shape
    angle = np.random.uniform(*angle_range)
    scale = np.random.uniform(*scale_range)
    
    # Rotation matrix
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, scale)
    
    # Apply transformation
    transformed = cv2.warpAffine(image, M, (w, h), 
                                 borderMode=cv2.BORDER_CONSTANT, 
                                 borderValue=0)
    return transformed

def perspective_warp(image, intensity=0.05):
    """
    Slight perspective distortion (simulates camera angle variations).
    """
    h, w = image.shape
    src_points = np.float32([[0, 0], [w-1, 0], [0, h-1], [w-1, h-1]])
    
    # Add random offsets
    offset = intensity * w
    dst_points = np.float32([
        [np.random.uniform(-offset, offset), np.random.uniform(-offset, offset)],
        [w-1 + np.random.uniform(-offset, offset), np.random.uniform(-offset, offset)],
        [np.random.uniform(-offset, offset), h-1 + np.random.uniform(-offset, offset)],
        [w-1 + np.random.uniform(-offset, offset), h-1 + np.random.uniform(-offset, offset)]
    ])
    
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    warped = cv2.warpPerspective(image, M, (w, h), 
                                 borderMode=cv2.BORDER_CONSTANT, 
                                 borderValue=0)
    return warped

def stroke_skeleton_variation(image, smooth_factor=0.5):
    """
    Vary the smoothness/roughness of stroke edges.
    """
    # Add small perturbations to binary edges
    edges = cv2.Canny(image, 50, 150)
    perturbed = image.copy()
    
    if np.random.random() > 0.5:
        # Smooth edges
        perturbed = cv2.GaussianBlur(image, (3, 3), smooth_factor)
        _, perturbed = cv2.threshold(perturbed, 127, 255, cv2.THRESH_BINARY)
    else:
        # Roughen edges
        kernel = np.ones((2, 2), np.uint8)
        perturbed = cv2.morphologyEx(image, cv2.MORPH_GRADIENT, kernel)
        perturbed = cv2.addWeighted(image, 0.7, perturbed, 0.3, 0)
    
    return perturbed

def add_shadow_effect(image, offset=(2, 2), opacity=0.3):
    """
    Add slight shadow (simulates lighting variation).
    """
    h, w = image.shape
    shadow = np.zeros_like(image)
    dx, dy = offset
    shadow[max(0, dy):min(h, h+dy), max(0, dx):min(w, w+dx)] = image[max(0, -dy):min(h, h-dy), max(0, -dx):min(w, w-dx)]
    
    result = cv2.addWeighted(image, 1 - opacity, shadow, opacity, 0)
    return np.clip(result, 0, 255).astype(np.uint8)

def random_crop_and_pad(image, crop_ratio=0.9):
    """
    Random crop and resize back (simulates framing variations).
    """
    h, w = image.shape
    crop_h = int(h * crop_ratio)
    crop_w = int(w * crop_ratio)
    
    # Random crop
    y = np.random.randint(0, h - crop_h)
    x = np.random.randint(0, w - crop_w)
    cropped = image[y:y+crop_h, x:x+crop_w]
    
    # Resize back
    resized = cv2.resize(cropped, (w, h), interpolation=cv2.INTER_AREA)
    return resized

# -------------------------------
# 2. Main Variant Generator Class
# -------------------------------

class StrokeVariantGenerator:
    """
    Generates realistic variants from a single perfect stroke image.
    """
    def __init__(self, 
                 elastic_alpha_range=(10, 30),
                 thickness_range=(-0.3, 0.3),
                 noise_range=(0.01, 0.05),
                 rotation_range=(-20, 20),
                 scale_range=(0.8, 1.2)):
        
        self.elastic_alpha_range = elastic_alpha_range
        self.thickness_range = thickness_range
        self.noise_range = noise_range
        self.rotation_range = rotation_range
        self.scale_range = scale_range
        
    def generate_variant(self, image, intensity='medium'):
        """
        Generate a single variant with random parameters.
        intensity: 'low', 'medium', 'high' - controls transformation strength
        """
        # Convert to numpy if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Ensure binary
        _, image = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
        
        # Intensity multipliers
        intensity_map = {'low': 0.5, 'medium': 1.0, 'high': 1.5}
        mult = intensity_map[intensity]
        
        # Apply transformations in sequence (order matters)
        variant = image.copy()
        
        # 1. Elastic deformation (primary stroke variation)
        if np.random.random() > 0.3:  # 70% chance
            alpha = np.random.uniform(*self.elastic_alpha_range) * mult
            sigma = np.random.uniform(2, 4)
            variant = elastic_deform(variant, alpha, sigma)
        
        # 2. Rotation and scaling
        variant = rotate_and_scale(variant, 
                                  angle_range=(self.rotation_range[0]*mult, self.rotation_range[1]*mult),
                                  scale_range=self.scale_range)
        
        # 3. Thickness variation
        if np.random.random() > 0.4:  # 60% chance
            thickness = np.random.uniform(*self.thickness_range) * mult
            variant = stroke_thickness_variation(variant, thickness)
        
        # 4. Perspective warp
        if np.random.random() > 0.5:  # 50% chance
            variant = perspective_warp(variant, intensity=0.03 * mult)
        
        # 5. Edge smoothness variation
        if np.random.random() > 0.6:  # 40% chance
            variant = stroke_skeleton_variation(variant, smooth_factor=0.5 * mult)
        
        # 6. Add noise/artifacts
        noise_level = np.random.uniform(*self.noise_range) * mult
        variant = add_stroke_noise(variant, noise_level)
        
        # 7. Shadow effect
        if np.random.random() > 0.7:  # 30% chance
            variant = add_shadow_effect(variant)
        
        # 8. Random crop (10% chance)
        if np.random.random() > 0.9:
            variant = random_crop_and_pad(variant)
        
        # Ensure binary output
        _, variant = cv2.threshold(variant, 127, 255, cv2.THRESH_BINARY)
        
        return variant
    
    def generate_variants(self, image, num_variants=50, intensity_distribution='mixed'):
        """
        Generate multiple variants.
        intensity_distribution: 'mixed' (random intensities) or 'medium' (all same)
        """
        variants = []
        
        for i in range(num_variants):
            if intensity_distribution == 'mixed':
                # Mix of low, medium, high intensity variants
                intensity = np.random.choice(['low', 'medium', 'high'], p=[0.3, 0.5, 0.2])
            else:
                intensity = intensity_distribution
            
            variant = self.generate_variant(image, intensity)
            variants.append(variant)
        
        return variants

# -------------------------------
# 3. Dataset Builder from Templates
# -------------------------------

def create_dataset_from_templates(template_dir, output_dir, num_variants_per_class=100):
    """
    Creates a full dataset from one perfect template per class.
    
    Args:
        template_dir: Path with one image per class (named class_0.png, class_1.png, etc.)
        output_dir: Where to save generated dataset
        num_variants_per_class: Number of variants to generate per class
    """
    template_dir = Path(template_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize generator
    generator = StrokeVariantGenerator()
    
    # Get all template images
    template_files = sorted(template_dir.glob("*.png")) + \
                     sorted(template_dir.glob("*.jpg")) + \
                     sorted(template_dir.glob("*.jpeg"))
    
    print(f"Found {len(template_files)} template classes")
    
    # Split: 80% train, 20% val
    for split in ['train', 'val']:
        (output_dir / split).mkdir(exist_ok=True)
    
    for class_idx, template_path in enumerate(template_files):
        print(f"\nProcessing class {class_idx}: {template_path.name}")
        
        # Load template
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        
        # Create class directories
        train_class_dir = output_dir / 'train' / f'class_{class_idx}'
        val_class_dir = output_dir / 'val' / f'class_{class_idx}'
        train_class_dir.mkdir(exist_ok=True)
        val_class_dir.mkdir(exist_ok=True)
        
        # Generate variants
        num_train = int(num_variants_per_class * 0.8)
        num_val = num_variants_per_class - num_train
        
        print(f"  Generating {num_train} training variants...")
        train_variants = generator.generate_variants(template, num_train, 'mixed')
        
        print(f"  Generating {num_val} validation variants...")
        val_variants = generator.generate_variants(template, num_val, 'mixed')
        
        # Save training variants
        for i, variant in enumerate(tqdm(train_variants, desc="  Saving train")):
            cv2.imwrite(str(train_class_dir / f'variant_{i:04d}.png'), variant)
        
        # Save validation variants
        for i, variant in enumerate(tqdm(val_variants, desc="  Saving val")):
            cv2.imwrite(str(val_class_dir / f'variant_{i:04d}.png'), variant)
        
        # Also save the original template in train (as reference)
        cv2.imwrite(str(train_class_dir / 'template_original.png'), template)
    
    print(f"\n✅ Dataset created at {output_dir}")
    print(f"   Total images: {len(template_files) * num_variants_per_class}")
    print(f"   Train/Val split: 80/20")

# -------------------------------
# 4. Visualization & Quality Check
# -------------------------------

def visualize_variants(template_path, num_variants=9):
    """
    Visualize generated variants for quality inspection.
    """
    template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
    generator = StrokeVariantGenerator()
    variants = generator.generate_variants(template, num_variants, 'mixed')
    
    # Plot
    fig, axes = plt.subplots(3, 3, figsize=(10, 10))
    axes = axes.ravel()
    
    axes[0].imshow(template, cmap='gray')
    axes[0].set_title("Original Template")
    axes[0].axis('off')
    
    for i, variant in enumerate(variants[:8]):
        axes[i+1].imshow(variant, cmap='gray')
        axes[i+1].set_title(f"Variant {i+1}")
        axes[i+1].axis('off')
    
    plt.tight_layout()
    plt.show()

# -------------------------------
# 5. Advanced: Progressive Difficulty
# -------------------------------

def create_progressive_dataset(template_dir, output_dir):
    """
    Creates dataset with progressive difficulty levels.
    Useful for curriculum learning.
    """
    template_dir = Path(template_dir)
    output_dir = Path(output_dir)
    
    difficulties = ['easy', 'medium', 'hard']
    variants_per_difficulty = 30
    
    generator = StrokeVariantGenerator()
    template_files = sorted(template_dir.glob("*.png"))
    
    for class_idx, template_path in enumerate(template_files):
        template = cv2.imread(str(template_path), cv2.IMREAD_GRAYSCALE)
        
        for difficulty in difficulties:
            class_dir = output_dir / difficulty / f'class_{class_idx}'
            class_dir.mkdir(parents=True, exist_ok=True)
            
            variants = generator.generate_variants(
                template, 
                variants_per_difficulty, 
                intensity_distribution=difficulty
            )
            
            for i, variant in enumerate(variants):
                cv2.imwrite(str(class_dir / f'variant_{i:04d}.png'), variant)
    
    print(f"✅ Progressive dataset created at {output_dir}")

# -------------------------------
# 6. Main Execution Example
# -------------------------------

if __name__ == "__main__":
    # Example 1: Quick test with visualization
    # visualize_variants("path/to/template.png", num_variants=9)
    
    # Example 2: Create full dataset
    create_dataset_from_templates(
        template_dir="image-context/",           # Folder with 15 perfect samples
        output_dir="dataset/",     # Output folder
        num_variants_per_class=200           # 200 variants per class
    )
    
    # Example 3: Create progressive difficulty dataset
    # create_progressive_dataset("templates/", "progressive_dataset/")