// ideogram46_parity host commands (owner WP2). Register more commands here with
// IDEOGRAM46_PARITY_COMMAND; this file is added by the area's sources.cmake.
#include "tools/parity/parity.hpp"

IDEOGRAM46_PARITY_COMMAND(host, "host", "host-stage parity against reference dumps (WP2)") {
  return ::ideogram46_parity::NotImplemented("host", "WP2");
}
