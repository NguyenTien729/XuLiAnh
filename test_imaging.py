"""Kiểm tra hồi quy tách hình màu; chạy: python -m unittest test_imaging."""
import unittest
from PIL import Image, ImageDraw
from imaging import shape_foreground, components


class ColorSegmentationTests(unittest.TestCase):
    def test_bright_shapes_on_mint_background(self):
        image = Image.new('RGB', (420, 160), (195, 245, 222))
        draw = ImageDraw.Draw(image)
        draw.ellipse((15, 30, 85, 100), fill='#ffdb00')
        draw.rectangle((110, 30, 180, 100), fill='#ff5555')
        draw.polygon([(230, 25), (195, 110), (265, 110)], fill='#3bc3df')
        draw.rectangle((290, 30, 400, 100), fill='#ffc25d')
        mask = shape_foreground(image)
        self.assertFalse(mask[0, 0])
        for x in (50, 140, 230, 340):
            self.assertTrue(mask[70, x])
        self.assertEqual(len(list(components(mask, min_area=45))), 4)

    def test_monochrome_and_empty_images(self):
        for background, ink in [('white', 'black'), ('black', 'white')]:
            image = Image.new('RGB', (100, 100), background)
            self.assertFalse(shape_foreground(image).any())
            ImageDraw.Draw(image).rectangle((20, 20, 70, 70), fill=ink)
            self.assertEqual(len(list(components(shape_foreground(image)))), 1)


if __name__ == '__main__':
    unittest.main()
