# Parity driver commands owned by WP1/the integrator. Area commands are added
# by the area fragments (cmd_<area>.cpp).
ideogram46_sources(ideogram46_parity cmd_sample.cpp)
ideogram46_test(NAME ideogram46.parity.selftest TARGET ideogram46_parity
  ARGS selftest LABELS "cpu;parity")
