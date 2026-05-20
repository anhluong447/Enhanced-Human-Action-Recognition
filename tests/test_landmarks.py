import unittest
import numpy as np
from harlem.landmarks.extractor import LandmarkExtractor

class TestLandmarks(unittest.TestCase):
    def test_calculate_angle_right_angle(self):
        """Verifies that a 90 degree angle yields exactly pi/2 radians."""
        a = [0.0, 1.0]
        b = [0.0, 0.0]
        c = [1.0, 0.0]
        
        angle = LandmarkExtractor.calculate_angle(a, b, c)
        self.assertAlmostEqual(angle, np.pi / 2, places=5)

    def test_calculate_angle_straight_line(self):
        """Verifies that a flat line yields pi radians (or close to 0 due to direction, but here it's pi)."""
        a = [-1.0, 0.0]
        b = [0.0, 0.0]
        c = [1.0, 0.0]
        
        angle = LandmarkExtractor.calculate_angle(a, b, c)
        self.assertAlmostEqual(angle, np.pi, places=5)

    def test_calculate_angle_acute_angle(self):
        """Verifies a 45 degree angle calculation."""
        a = [1.0, 1.0]
        b = [0.0, 0.0]
        c = [1.0, 0.0]
        
        angle = LandmarkExtractor.calculate_angle(a, b, c)
        self.assertAlmostEqual(angle, np.pi / 4, places=5)

if __name__ == "__main__":
    unittest.main()
