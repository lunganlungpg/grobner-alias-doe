# Changelog

## Unreleased

- The live page is easier to read and to use: darker links, menu links that are easier to hit. It passes the axe-core check for WCAG 2.2 AA.

- Fixed: levels such as 0.1, 0.2 and 0.7 were taken as the binary numbers closest to them, which do not add up to 1. For mixture designs the relation A + B + C = 1 was therefore missed. Decimals and simple fractions are now exact.
- `es2_bound` is 0 when all columns can be orthogonal; it was negative.

## 0.1.0 (2026-12-26)

- First version: package, tests, worked examples, methods and interactive page.
