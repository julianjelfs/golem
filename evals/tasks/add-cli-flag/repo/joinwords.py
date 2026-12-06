import argparse


def main(argv=None):
    parser = argparse.ArgumentParser(description="Join words.")
    parser.add_argument("words", nargs="+")
    parser.add_argument("--sep", default=" ")
    args = parser.parse_args(argv)
    print(args.sep.join(args.words))


if __name__ == "__main__":
    main()
