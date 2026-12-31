"""Compatibility entry point for the empirical figures."""

from primary_figures import contrasts as gains, identity, edits as revision, risk, response
from transfer_figures import operations, evolution, languages


def run():
    for plot in [gains, identity, revision, risk, response, operations, evolution, languages]:
        plot()


if __name__ == "__main__":
    run()
