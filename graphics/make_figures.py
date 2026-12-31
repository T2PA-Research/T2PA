"""Build all ten paper figures at their final physical width."""

from primary_figures import witness, contrasts, identity, edits, risk, response
from transfer_figures import operations, evolution, languages
from pipeline import diagram

FIGURES = (
    witness,
    diagram,
    contrasts,
    identity,
    edits,
    risk,
    response,
    operations,
    evolution,
    languages,
)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("numbers", type=int, nargs="*", help="figure numbers, default all")
    args = parser.parse_args()
    for i in args.numbers or range(1, len(FIGURES) + 1):
        if not 1 <= i <= len(FIGURES):
            parser.error(f"figure {i} is out of range")
        FIGURES[i - 1]()
