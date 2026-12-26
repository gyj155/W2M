"""Phrase boundaries and mask alignment for both checkpoint formats."""

import unittest

from w2m.data.phrases import (
    LEGACY_PROTOCOL,
    SA2VA_PROTOCOL,
    mark_phrases,
    normalize_prompt,
    parse_spans,
    translate_markup,
)
from w2m.inference.dialogue import unpack_answer


class PhraseTests(unittest.TestCase):
    def test_round_trip_for_each_checkpoint_protocol(self):
        caption = "A blue bus behind a bus stop."
        regions = [{"start": 2, "end": 10}, {"start": 20, "end": 28}]
        for protocol in (LEGACY_PROTOCOL, SA2VA_PROTOCOL):
            with self.subTest(protocol=protocol.version):
                marked = mark_phrases(caption, regions, protocol)
                self.assertEqual(
                    unpack_answer(marked, "<STOP>", protocol), (caption, regions)
                )
                self.assertEqual(unpack_answer(marked, "<STOP>"), (caption, regions))

    def test_boundaries_are_excluded(self):
        spans = parse_spans([10, 20, 51, 52, 21, 11], 20, 21)
        self.assertEqual([(r.start, r.end) for r in spans], [(2, 4)])

    def test_prompt_maps_to_both_checkpoint_vocabularies(self):
        for dest in (LEGACY_PROTOCOL, SA2VA_PROTOCOL):
            expected = f"Segment {dest.start}the blue bus{dest.end}."
            for src in (LEGACY_PROTOCOL, SA2VA_PROTOCOL):
                text = f"Segment {src.start}the blue bus{src.end}."
                self.assertEqual(translate_markup(text, dest), expected)

    def test_readout_offsets_survive_markup_translation(self):
        text = "Beside <p_s>a bus<p_e> is the tree."
        begin = text.index("the tree")
        message = {"content": text, "readouts": [{"start": begin, "end": begin + 8}]}
        updated = normalize_prompt(message, SA2VA_PROTOCOL)
        region = updated["readouts"][0]
        self.assertEqual(
            updated["content"][region["start"] : region["end"]], "the tree"
        )
        self.assertEqual(message["content"], text)

    def test_prompt_rejects_crossed_delimiters(self):
        with self.assertRaises(ValueError):
            translate_markup("<p>bus<p_e>", SA2VA_PROTOCOL)

    def test_malformed_mixed_answer(self):
        with self.assertRaises(ValueError):
            unpack_answer("<p_s>bus</p>", "<STOP>")


if __name__ == "__main__":
    unittest.main()
