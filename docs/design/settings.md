# Settings resolution

## knurlogic/tuning/preferences.py

Beside the strategy (the default launch preset), these settings are not a
model's to vary and so are not kept per base model:

- **compaction** (`tuning/groups.COMPACT_KNOBS`) -- how a server compacts
  a long conversation. Policy, not a property of any model. Every model
  server on the machine reads it per request, so a change applies to the
  next request of every running model.
- **the prompt cache on disk** (`tuning/groups.PROMPT_CACHE_KNOBS`) --
  one cache directory holds every model's saves, so one budget and one
  TTL cover them all; read at each save and read-back.
- **the temperature limit** (`KNURLOGIC_TEMP_LIMIT_C`,
  `tuning/groups.THERMAL_KNOBS`; off unless set, Noah 2026-10-25) --
  pause generation between steps while this machine's hottest sensor
  (`machine/metrics.temp_c`, what the page shows) is at or over the limit,
  until it is 10 °C cooler or 2 minutes have passed
  (`engine/runtime/cooling`). Set on every machine together, but each
  pauses on its own sensors: on a split every rank checks before its
  step's exchange, so a hot rank holds the others waiting outside a step
  -- the page's stall watch (cluster/jobs.Watch) counts only busy ranks,
  and liveness is the kernel's keepalive, so a pause never reads as a
  stall. The time shows in each request's timing as `cooling`. Read
  every few seconds, so a change applies at once. With no limit set, a machine at
  80 °C or more gets a nudge under its thermal row on the page (each
  machine's snapshot carries its `temp_limit_c`, interfaces/page/nodes).
- **per-chip rounding** (`KNURLOGIC_PER_CHIP_ROUNDING`; on, the default,
  lets each chip run its own fastest kernel; off rounds the same on every
  chip) -- a property of the cluster's hardware mix, not of a model; only
  the benchmark preset sets it (off). Read at launch; unset is on. The
  page offers on/off only; `auto` (off only across GPU generations) is
  still taken from `--set`.

Kept in `~/.config/knurlogic/settings.json` (`XDG_CONFIG_HOME` honoured),
beside the allowance and the strategy; the page's Knurlogic tab applies it
to every machine, each through its own page. What is saved here beats the
same name in a server's environment (a per-model launch value saved before
compaction became knurlogic-wide is ignored rather than left to shadow
it); an explicit `--set` of per-chip rounding still beats it at that
launch.

## knurlogic/tuning/resolve.py

The resolver owns the final value of every knob. It does not write env
files and it does not hope one wins: an env file that sets a knob and is
sourced before another that assigns the same knob unconditionally silently
benchmarks the second value twice. Anything that resolves settings must
hand back one dict and be the last word on it.

Headroom is an input, not something this package detects. Machine
inventory belongs to whatever manages the machines.

**One machine or several.** A cluster resolves the same knobs against a
different budget per node, because the machines differ and because each
node holds only its shard. So `resolve()` takes either a byte count (one
machine, one `Resolution`) or nodes (a `ClusterResolution`, one
`Resolution` each).

What a node holds is a placement question, and placement belongs to
whatever does the sharding. When nobody says, the shard is assumed
proportional to the node's working set, which is an assumption and is
recorded as a note on every resolution that rides on it, not a
measurement.
