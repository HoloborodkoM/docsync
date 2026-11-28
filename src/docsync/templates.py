PRE_COMMIT = """# .pre-commit-config.yaml: fast consistency check before a commit (table 2.12, UC2).
# A non-zero exit code cancels the commit; `git commit --no-verify` bypasses the hook.
repos:
  - repo: local
    hooks:
      - id: docsync-docs
        name: docsync - changed documentation against code (UC2)
        entry: docsync check-docs --staged
        language: system
        pass_filenames: false
        always_run: true
      - id: docsync-fast
        name: docsync - stale references in documentation (lambda, sigma)
        entry: docsync check --staged --fast
        language: system
        pass_filenames: false
        always_run: true
"""

GITHUB = """# .github/workflows/docsync.yml: proposals for documentation in pull requests (UC1, UC2).
name: docsync
on:
  pull_request:
    types: [opened, synchronize, reopened]
permissions:
  contents: read
  pull-requests: write
jobs:
  docsync:
    runs-on: ubuntu-latest
    timeout-minutes: 60
    steps:
      - uses: actions/checkout@v4
        with:
          ref: ${{ github.event.pull_request.head.sha }}
          fetch-depth: 0
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
      - name: Cache models and docsync data
        uses: actions/cache@v4
        with:
          path: |
            ~/.cache/huggingface
            .docsync/cache
            .docsync/index
          key: docsync-${{ runner.os }}-${{ hashFiles('.docsync.yaml') }}
      - name: Install docsync
        # editable install keeps config/default.yaml and config/thresholds.yaml next to the package
        run: |
          git clone --depth 1 --branch v0.1.0 https://github.com/HoloborodkoM/docsync.git "$RUNNER_TEMP/docsync"
          pip install -e "$RUNNER_TEMP/docsync[ml]"
      - name: Run docsync
        env:
          GITHUB_TOKEN: ${{ secrets.GITHUB_TOKEN }}
          OPENROUTER_API_KEY: ${{ secrets.OPENROUTER_API_KEY }}
        # Pull requests from forks get no secrets and a read-only token: docsync switches to the
        # check-only mode by itself and writes the report to the job summary.
        run: docsync ci
"""

GITLAB = """# .gitlab-ci.yml (fragment): proposals for documentation in merge requests (UC1, UC2).
# Variables: GITLAB_TOKEN (project access token, scope api), OPENROUTER_API_KEY (masked).
docsync:
  image: python:3.10
  stage: test
  rules:
    - if: $CI_PIPELINE_SOURCE == "merge_request_event"
  variables:
    GIT_DEPTH: "0"
    HF_HOME: "$CI_PROJECT_DIR/.cache/huggingface"
  cache:
    key: docsync
    paths:
      - .cache/huggingface
      - .docsync/cache
      - .docsync/index
  script:
    - git clone --depth 1 --branch v0.1.0 https://github.com/HoloborodkoM/docsync.git /tmp/docsync
    - pip install -e "/tmp/docsync[ml]"
    - docsync ci
  allow_failure: true
"""

TEMPLATES = {"pre-commit": PRE_COMMIT, "github": GITHUB, "gitlab": GITLAB}
TARGETS = {"pre-commit": ".pre-commit-config.yaml", "github": ".github/workflows/docsync.yml",
           "gitlab": ".gitlab-ci.yml"}