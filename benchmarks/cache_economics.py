"""Compare measured provisioning times across matched cache benchmark runs."""

import argparse
from fractions import Fraction
import json
import math


def seconds(value):
    duration = float(value)
    if not math.isfinite(duration) or duration < 0:
        raise argparse.ArgumentTypeError("expected a finite, nonnegative duration")
    # Preserve decimal timing precision through the strict break-even division.
    return Fraction(str(duration))


def nonnegative_integer(value):
    count = int(value)
    if count < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative reuse count")
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uncached-seconds", required=True, type=seconds,
                        help="elapsed time of the uncached control")
    parser.add_argument("--cold-seconds", required=True, type=seconds,
                        help="elapsed time of a cold run that published successfully")
    parser.add_argument("--warm-seconds", required=True, type=seconds,
                        help="elapsed time of a verified compatible hit")
    parser.add_argument("--warm-reuses", type=nonnegative_integer, default=1,
                        help="reuse count for the net savings calculation (default: 1)")
    args = parser.parse_args()

    try:
        report = compare(args.uncached_seconds, args.cold_seconds, args.warm_seconds, args.warm_reuses)
    except OverflowError:
        parser.error("the requested reuse count produces a savings value too large to report")
    print(json.dumps(report, indent=2))


def compare(uncached_seconds, cold_seconds, warm_seconds, warm_reuses):
    uncached_seconds, cold_seconds, warm_seconds = (
        value if isinstance(value, Fraction) else seconds(value)
        for value in (uncached_seconds, cold_seconds, warm_seconds)
    )
    cold_overhead = cold_seconds - uncached_seconds
    warm_savings = uncached_seconds - warm_seconds
    break_even = max(0, cold_overhead // warm_savings + 1) if warm_savings > 0 else None
    net_savings = warm_reuses * warm_savings - cold_overhead
    return {
        "uncached_seconds": float(uncached_seconds),
        "cold_seconds": float(cold_seconds),
        "warm_seconds": float(warm_seconds),
        "observed_cold_overhead_seconds": float(cold_overhead),
        "signed_warm_savings_seconds": float(warm_savings),
        "break_even_warm_reuses": break_even,
        "evaluated_warm_reuses": warm_reuses,
        "net_savings_seconds": float(net_savings),
    }


if __name__ == "__main__":
    main()
