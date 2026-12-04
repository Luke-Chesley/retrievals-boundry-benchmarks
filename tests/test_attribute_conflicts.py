import unittest

from attribute_conflicts import parse, signals


class ConflictTests(unittest.TestCase):
    def flags(self, q,d):
        return signals(parse(q),parse(d))

    def test_numeric_under_explicit_units(self):
        self.assertEqual(self.flags('13 inch monitor','15-inch monitor'),{'length'})
        self.assertEqual(self.flags('13 inch monitor','15 inch monitor'),{'length'})
        self.assertEqual(self.flags('128 gb sd card','sd card model 256'),set())
        self.assertEqual(self.flags('128 gb sd card','256 GB sd card suits 128 GB devices'),set())

    def test_convert_compatible_units(self):
        self.assertEqual(self.flags('10 inches','25.4 cm'),set())
        self.assertEqual(self.flags('1 tb','1000 gb'),set())
        self.assertEqual(self.flags('13 inches','33 cm'),set())

    def test_abstain_on_dims(self):
        self.assertEqual(self.flags('6x8 inches','5x7 inches'),set())

    def test_model_generation(self):
        self.assertEqual(self.flags('iphone 14 case','iphone 15 case'),{'iphone'})
        self.assertEqual(self.flags('iphone 14 case','fits iphone 14 and iphone 15'),set())
        self.assertEqual(self.flags('iphone 14 pro','iphone 14 plus'),set())
        self.assertEqual(self.flags('iphone 14 case','case for pixel 9'),set())

    def test_accessory_relation(self):
        self.assertEqual(self.flags('iphone 14','case for iphone 14'),{'accessory_relation'})
        self.assertEqual(self.flags('iphone 14 case','case for iphone 14'),set())
        self.assertEqual(self.flags('iphone 14','iphone 14 with bundled case'),set())
