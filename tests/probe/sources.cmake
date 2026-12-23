# Probe test (owner WP1): matches Ideogram46Pipeline only; no server.
ideogram46_sources(ideogram46_probe_test probe_test.cpp)
ideogram46_test(NAME ideogram46.probe.matches_class TARGET ideogram46_probe_test
  ARGS probe.matches_class LABELS cpu)
ideogram46_test(NAME ideogram46.probe.rejects_other_class TARGET ideogram46_probe_test
  ARGS probe.rejects_other_class LABELS cpu)
ideogram46_test(NAME ideogram46.probe.rejects_missing_or_invalid TARGET ideogram46_probe_test
  ARGS probe.rejects_missing_or_invalid LABELS cpu)
