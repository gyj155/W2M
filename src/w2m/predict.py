"""Segment the object described by a question and save a binary PNG."""

import argparse

from PIL import Image

from .inference import Conversation
from .pretrained import load_pretrained


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--question", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    model, tokenizer, config = load_pretrained(args.model)
    session = Conversation(model, tokenizer, config, args.image)
    Image.fromarray(session.segment(args.question) * 255).save(args.output)


if __name__ == "__main__":
    main()
