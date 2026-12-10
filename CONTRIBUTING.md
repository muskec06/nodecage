# Contributing

Thanks for your interest. Before opening a pull request:

1. Sign off every commit (`git commit -s`). The `Signed-off-by:` line certifies the
   [Developer Certificate of Origin](https://developercertificate.org/): you wrote the
   change or have the right to submit it under the project's license (Apache-2.0).
2. `bash scripts/setup.sh && bash scripts/check.sh` must end with `check: OK`.
3. New source files start with `# SPDX-License-Identifier: Apache-2.0`.
4. Performance claims need a benchmark against the baseline (`bench/`).

Security issues: please do not open a public issue; use GitHub's
"Report a vulnerability" (Security tab) instead.
