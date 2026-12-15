# Accessibility Statement

gBench aims to be usable by everyone across both its command-line interface and
the optional `gbench-web` workstation UI.

## What We Support

- **CLI (`gbench`)**: Plain-text output on stdout and stderr, status labels that
  do not rely solely on terminal color, and structured JSON/CSV result files for
  screen readers or external analysis tools.
- **Web UI (`gbench-web`)**: Semantic HTML form labels, ARIA attributes on
  interactive controls, keyboard-accessible navigation and field help popovers,
  and both dark and light high-contrast color themes.

## Known Limitations

- Interactive Recharts visualizations in the run detail and comparison views are
  primarily visual; underlying numbers are available in the accompanying tables
  and exported JSON/CSV artifacts.
- Rapidly streaming live log output in the queue view may be verbose for screen
  readers; logs can be filtered or read directly from the saved log files.

## Reporting Accessibility Barriers

If you encounter an accessibility issue in the CLI, Web UI, or documentation,
please open a GitHub issue with the steps to reproduce and the assistive
technology or browser you are using so we can fix it.
