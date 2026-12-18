"""Exercise the final two tasks with generated images and a local camera."""

import argparse
import math

from . import q3, q9
from .demo import Synthetic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--review", action="store_true", help="fit all pairs after the synthetic hold"
    )
    options.add_argument(
        "--sharp",
        action="store_true",
        help="use a sharp array for automatic measurement",
    )
    args = parser.parse_args()
    position = q3.measure(Synthetic())
    print(
        f"Synthetic Q3    x = {position['x'] * 1e6:.3f} um    y = {position['y'] * 1e6:.3f} um"
    )
    camera = (
        Synthetic(angle_deg=7.0, blur_nm=(4.0, 5.0, 6.0)) if args.sharp else Synthetic()
    )
    run = q9.Locked()
    answer = run.measure(camera)
    sweep = run.notes["focus_sweep"]
    print(
        f"Synthetic Q9    {len(sweep['sharp'])} previews    focus offset = {sweep['delta_um']:+d} um    native views = {len(run.frames)}"
    )
    if answer is None:
        print("HOLD    No automatic candidate after three fields.")
        if not args.review:
            return
        answer = run.review()
        print("Optical review used the existing fields.")
    decision = run.notes["angle_decision"]
    print(
        f"Q9 candidate    {math.degrees(answer['value']):.1f} deg    {answer['value']:.6f} rad    views = {decision['views']}"
    )


if __name__ == "__main__":
    main()
