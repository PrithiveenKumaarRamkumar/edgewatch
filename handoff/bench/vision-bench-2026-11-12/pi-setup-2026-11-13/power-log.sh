#!/usr/bin/env bash
# Once a second: time, IRO's 5 V input, the throttle flags and the SoC temperature (vision-bench setup, 2026-11-13).
end=$(( $(date +%s) + ${1:-3600} ))
while [ "$(date +%s)" -lt "$end" ]; do
  printf '%s %s %s %s\n' "$(date +%T)" "$(vcgencmd pmic_read_adc EXT5V_V | sed 's/.*=//')" \
    "$(vcgencmd get_throttled | sed 's/.*=//')" "$(vcgencmd measure_temp | sed 's/.*=//')"
  sleep 1
done
