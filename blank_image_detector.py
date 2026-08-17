import cv2
import numpy as np
from pathlib import Path
from typing import Union, Tuple

class BlankImageDetector:
    """
    Detects blank, nearly-blank, or low-information images.
    Useful for filtering out placeholder or corrupted images from processing pipelines.
    """
    
    def __init__(
        self,
        color_variance_threshold: float = 100,
        edge_threshold: float = 50,
        std_dev_threshold: float = 5
    ):
        """
        Initialize the detector with configurable thresholds.
        
        Args:
            color_variance_threshold: Max allowed variance in pixel values (0-255).
                Lower = stricter (detects more subtle blanks). Default: 100
            edge_threshold: Minimum edge detection response. 
                Lower = more sensitive. Default: 50
            std_dev_threshold: Minimum standard deviation of pixel values.
                Lower = stricter. Default: 5
        """
        self.color_variance_threshold = color_variance_threshold
        self.edge_threshold = edge_threshold
        self.std_dev_threshold = std_dev_threshold
    
    def is_blank_by_variance(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Detect blank images using color variance.
        Blank images have very low variance across all channels.
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (is_blank, variance_value)
        """
        if image is None or image.size == 0:
            return True, 0.0
        
        # Convert to grayscale if color image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate variance
        variance = np.var(gray)
        is_blank = variance < self.color_variance_threshold
        
        return is_blank, variance
    
    def is_blank_by_edge_detection(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Detect blank images using edge detection.
        Blank images have very few/weak edges.
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (is_blank, edge_response_sum)
        """
        if image is None or image.size == 0:
            return True, 0.0
        
        # Convert to grayscale if color image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Calculate edge response
        edge_sum = np.sum(edges) / 255  # Normalize
        is_blank = edge_sum < self.edge_threshold
        
        return is_blank, edge_sum
    
    def is_blank_by_std_dev(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Detect blank images using standard deviation.
        Blank images have very low standard deviation.
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (is_blank, std_dev_value)
        """
        if image is None or image.size == 0:
            return True, 0.0
        
        # Convert to grayscale if color image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate standard deviation
        std_dev = np.std(gray)
        is_blank = std_dev < self.std_dev_threshold
        
        return is_blank, std_dev
    
    def is_blank_by_histogram(self, image: np.ndarray) -> Tuple[bool, float]:
        """
        Detect blank images using histogram analysis.
        Blank images have very concentrated histograms (all pixels similar).
        
        Args:
            image: Input image (BGR or grayscale)
            
        Returns:
            Tuple of (is_blank, entropy_value)
        """
        if image is None or image.size == 0:
            return True, 0.0
        
        # Convert to grayscale if color image
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        # Calculate histogram
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256])
        hist = hist.flatten() / hist.sum()
        
        # Calculate entropy (information content)
        entropy = -np.sum(hist * np.log2(hist + 1e-5))
        
        # Low entropy = blank image
        is_blank = entropy < 2.0  # Typical blank images have entropy < 1-2
        
        return is_blank, entropy
    
    def is_blank(self, image: np.ndarray, method: str = "combined") -> bool:
        """
        Main detection method. Determines if image is blank.
        
        Args:
            image: Input image (can be filepath or numpy array)
            method: Detection method to use:
                - "variance": Use color variance
                - "edges": Use edge detection
                - "std_dev": Use standard deviation
                - "entropy": Use histogram entropy
                - "combined": Use all methods (image is blank if 2+ methods agree)
        
        Returns:
            True if image is detected as blank, False otherwise
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                return True
        
        if image is None or image.size == 0:
            return True
        
        # Single method detection
        if method == "variance":
            is_blank, _ = self.is_blank_by_variance(image)
            return is_blank
        
        elif method == "edges":
            is_blank, _ = self.is_blank_by_edge_detection(image)
            return is_blank
        
        elif method == "std_dev":
            is_blank, _ = self.is_blank_by_std_dev(image)
            return is_blank
        
        elif method == "entropy":
            is_blank, _ = self.is_blank_by_histogram(image)
            return is_blank
        
        elif method == "combined":
            # Use multiple methods for robustness
            blank_variance, _ = self.is_blank_by_variance(image)
            blank_edges, _ = self.is_blank_by_edge_detection(image)
            blank_std, _ = self.is_blank_by_std_dev(image)
            
            # Image is blank if 2 or more methods agree
            votes = sum([blank_variance, blank_edges, blank_std])
            return votes >= 2
        
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def analyze_image(self, image: Union[str, np.ndarray]) -> dict:
        """
        Detailed analysis of an image with all metrics.
        
        Args:
            image: Input image (filepath or numpy array)
        
        Returns:
            Dictionary with all detection metrics
        """
        # Load image if path is provided
        if isinstance(image, str):
            image = cv2.imread(image)
            if image is None:
                return {"error": "Could not load image"}
        
        if image is None or image.size == 0:
            return {"error": "Invalid image"}
        
        blank_var, var_val = self.is_blank_by_variance(image)
        blank_edges, edge_val = self.is_blank_by_edge_detection(image)
        blank_std, std_val = self.is_blank_by_std_dev(image)
        blank_entropy, entropy_val = self.is_blank_by_histogram(image)
        
        return {
            "image_shape": image.shape,
            "variance": {
                "value": float(var_val),
                "threshold": self.color_variance_threshold,
                "is_blank": blank_var
            },
            "edges": {
                "value": float(edge_val),
                "threshold": self.edge_threshold,
                "is_blank": blank_edges
            },
            "std_deviation": {
                "value": float(std_val),
                "threshold": self.std_dev_threshold,
                "is_blank": blank_std
            },
            "entropy": {
                "value": float(entropy_val),
                "threshold": 2.0,
                "is_blank": blank_entropy
            },
            "blank_votes": sum([blank_var, blank_edges, blank_std]),
            "is_blank_combined": sum([blank_var, blank_edges, blank_std]) >= 2
        }


# ============================================================================
# CONVENIENCE FUNCTIONS
# ============================================================================

def detect_blank_image(image_input) -> bool:
    """
    Simple one-liner to detect if an image is blank.
    
    Args:
        image_input: Path to image file (str) or numpy array (np.ndarray)
    
    Returns:
        True if blank, False otherwise
    """
    detector = BlankImageDetector()
    return detector.is_blank(image_input)


def batch_filter_blank_images(
    image_paths: list,
    verbose: bool = True
     ) -> Tuple[list, list]:
    """
    Filter out blank images from a batch.
    
    Args:
        image_paths: List of image file paths
        verbose: Print progress
    
    Returns:
        Tuple of (valid_images, blank_images)
    """
    detector = BlankImageDetector()
    valid_images = []
    blank_images = []
    
    for path in image_paths:
        if detector.is_blank(path):
            blank_images.append(path)
            if verbose:
                print(f"⚠️  Blank: {path}")
        else:
            valid_images.append(path)
            if verbose:
                print(f"✓ Valid: {path}")
    
    return valid_images, blank_images


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Example 1: Basic detection
    print("=" * 60)
    print("BLANK IMAGE DETECTOR - EXAMPLES")
    print("=" * 60)
    
    detector = BlankImageDetector()
    
    # Test with your blank image
    test_image_path = "30100020821.jpg"
    
    print(f"\n1. Simple Detection:")
    is_blank = detector.is_blank(test_image_path)
    print(f"   Image is blank: {is_blank}")
    
    # Example 2: Detailed analysis
    print(f"\n2. Detailed Analysis:")
    analysis = detector.analyze_image(test_image_path)
    for key, value in analysis.items():
        print(f"   {key}: {value}")
    
    # Example 3: Different methods
    print(f"\n3. Detection by Different Methods:")
    for method in ["variance", "edges", "std_dev", "entropy", "combined"]:
        result = detector.is_blank(test_image_path, method=method)
        print(f"   Method '{method}': {result}")
    
    # Example 4: Batch processing
    print(f"\n4. Batch Processing Example:")
    # image_paths = ["image1.jpg", "image2.jpg", "image3.jpg"]
    # valid, blank = batch_filter_blank_images(image_paths)
    # print(f"   Valid images: {len(valid)}")
    # print(f"   Blank images: {len(blank)}")
