"""Publish report.md as the fork homepage without changing UPSTREAM.md."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify without rewriting")
    args = parser.parse_args()
    report = (ROOT / "report.md").read_bytes()
    homepage = ROOT / "README.md"
    if args.check:
        if homepage.read_bytes() != report:
            raise SystemExit("README.md differs from report.md. Run python course/sync_homepage.py")
        print("PASS: homepage is identical to report.md")
    else:
        if not (ROOT / "UPSTREAM.md").exists():
            raise SystemExit("Preserve the upstream README as UPSTREAM.md first.")
        homepage.write_bytes(report)


if __name__ == "__main__":
    main()
