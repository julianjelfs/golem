import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Join words.")
    parser.add_argument("words", nargs="+")
    parser.add_argument("--sep", default=" ")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args(argv)
    words = args.words[::-1] if args.reverse else args.words
    print(args.sep.join(words))


if __name__ == "__main__":
    main()
