# Detector Calibration and Holdout Evaluation

## Context

The hardened Page-CUSUM detector removed most alarms from the 50,000-step
pilot, but the 972-point sweep showed that threshold tuning alone cannot
simultaneously provide near-zero pre-shift false alarms, short delay, and
no repeated post-shift alarms. A 10,000-step trajectory gave a different
result, so detector claims must be based on a reproducible calibration and
holdout protocol rather than one pilot trace.

## Decision

Add a pure-Python replay/evaluation layer and a command-line tool. The tool
reads detector event logs, receives shift boundaries only through a separate
manifest, and never writes oracle labels into detector events. It evaluates
each candidate DetectorConfig on calibration cases, ranks candidates using
false alarms, missing detections, delay, and repeated alarms, and reports the
same metrics on validation cases without using them for selection.

The manifest is JSON and contains separate calibration and validation lists.
Each case has a stable name, an externally provided event-log path, and a shift
step. Paths are hashed with SHA-256 and the output records the manifest digest,
detector configuration, and event-log digests. A path may not occur in both
splits.

## Metrics

For each case the evaluator reports:

- pre-shift false alarms and false-alarm rate per 10,000 events;
- the first post-shift boundary delay, missing-boundary status, and the count
  of additional post-shift boundaries;
- a tie-aware AUROC over a symmetric pre/post window. The post window stops
  at the first detected boundary (or at the horizon), preventing the detector
  reset from being scored as a second failure.

The ranking objective is deterministic and documented in the output:
missing boundaries, false alarms, repeated alarms, and delay are penalized in
that order. Validation metrics are never included in the ranking score.

## Scope and non-goals

This change does not redesign the detector or start the Gate 1 production
matrix. It first produces evidence that can distinguish a bad configuration
from a detector architecture that is incompatible with online training drift.
Any redesign must be justified by this holdout evidence and covered by a new
specification.

## Testing

Tests cover event-log schema validation, split disjointness, deterministic
ranking, delay/false-alarm accounting, tie-aware AUROC, and JSON output.
Existing detector parity and state round-trip tests remain unchanged.
